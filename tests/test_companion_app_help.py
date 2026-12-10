import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from opticnerve import __version__, cli
from opticnerve.body import RecordingBody
from opticnerve.companion.app_help import GROUNDING, NOTHING_FOUND, HelpArticle, HelpLibrary, guidance
from opticnerve.companion.remote import RemoteCamera
from opticnerve.companion.server import CompanionServer
from opticnerve.companion.tools import CAMERA_TOOL_NAMES, CompanionTools
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.products import ProductProfile
from opticnerve.realtime import VisionState
from opticnerve.realtime.elevenlabs import client_tool
from opticnerve.realtime.tools import ToolRunner

from .helpers import temp_home
from .test_realtime import FakeOut

BRAIN = {"id": "voice-only", "provider": "elevenlabs", "model": "audio-model", "vision": False}


def article_text(name, *, title=None, keywords="thing", related="", body="", header=None):
    fields = {
        "id": name,
        "title": title or f"{name.capitalize()} things",
        "keywords": keywords,
        "related": related,
        "last_reviewed": "2026-12-03",
    }
    fields.update(header or {})
    lines = [f"{key}: {value}" for key, value in fields.items() if value is not None]
    return "---\n" + "\n".join(lines) + f"\n---\n\n## Short answer\n\n{name.capitalize()} in short.\n\n{body}"


# camera weighs most as a keyword (alpha), then in a title (beta), then four times in a body (gamma).
SAMPLE = {
    "overview": article_text("overview", keywords="everything", related="alpha"),
    "alpha": article_text("alpha", keywords="camera, zoom in", related="beta, gamma"),
    "beta": article_text("beta", title="Beta camera", related="alpha"),
    "gamma": article_text("gamma", related="alpha", body="## Notes\n\nCamera, camera, camera and camera.\n"),
}
# As strong as beta and gamma, but beyond the three articles an answer carries; and far below the best match.
DELTA = article_text("delta", title="Delta camera", related="alpha")
EPSILON = article_text("epsilon", related="alpha", body="## Notes\n\nOne camera.\n")


def write_library(folder: Path, articles: dict) -> Path:
    for name, text in articles.items():
        (folder / f"{name}.md").write_text(text, encoding="utf-8", newline="")
    return folder


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)

    def test_an_answer_brings_two_whole_articles_and_a_short_third_in_the_conversation_language(self):
        library = HelpLibrary.load(write_library(self.folder, SAMPLE))
        result = library.lookup({"query": "Camera?"})
        self.assertTrue(result["ok"])
        self.assertEqual([article["id"] for article in result["articles"]], ["alpha", "beta", "gamma"])
        self.assertIn("Camera, camera", library.lookup({"article": "gamma"})["articles"][0]["text"])
        self.assertIn("## Short answer", result["articles"][1]["text"])
        self.assertEqual(result["articles"][2], {"id": "gamma", "title": "Gamma things", "short_answer": "Gamma in short."})
        self.assertIn("language of this conversation", result["guidance"])
        self.assertIn(GROUNDING, result["guidance"])
        self.assertEqual(result["see_also"], [])  # alpha's related articles are already in the answer.
        # A keyword phrase in the question counts as a whole.
        self.assertEqual(library.search("could you zoom in")[0].id, "alpha")

    def test_an_article_opens_by_id_with_the_titles_of_its_related_ones(self):
        library = HelpLibrary.load(write_library(self.folder, SAMPLE))
        result = library.lookup({"article": "alpha"})
        self.assertEqual([article["id"] for article in result["articles"]], ["alpha"])
        self.assertEqual(result["see_also"], [{"id": "beta", "title": "Beta camera"}, {"id": "gamma", "title": "Gamma things"}])
        schema = library.spec.parameters
        self.assertEqual(schema["properties"]["article"]["enum"], ["alpha", "beta", "gamma", "overview"])
        self.assertNotIn("required", schema)
        # ElevenLabs keeps the enum and gets a description for every parameter.
        agent_tool = client_tool(library.spec)["parameters"]["properties"]
        self.assertEqual(agent_tool["article"]["enum"], ["alpha", "beta", "gamma", "overview"])
        self.assertTrue(all(prop["description"] for prop in agent_tool.values()))
        # Models often send null for the parameter they leave out.
        self.assertEqual(library.lookup({"query": None, "article": "alpha"}), result)
        self.assertEqual(library.lookup({"query": "camera", "article": None})["articles"][0]["id"], "alpha")

    def test_an_answer_carries_at_most_three_articles_and_drops_far_weaker_ones(self):
        for case, articles, expected in (
            ("four strong matches", {**SAMPLE, "delta": DELTA}, ["alpha", "beta", "delta"]),
            ("a weak third", {**SAMPLE, "gamma": EPSILON.replace("epsilon", "gamma")}, ["alpha", "beta"]),
        ):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                library = HelpLibrary.load(write_library(Path(directory), articles))
                self.assertEqual([article.id for article in library.search("camera")], expected)

    def test_a_question_nothing_covers_says_so_instead_of_guessing(self):
        library = HelpLibrary.load(write_library(self.folder, SAMPLE))
        for query in ("submarine periscope", "what is it?"):  # Unknown words, or only common ones.
            with self.subTest(query=query):
                self.assertEqual(library.lookup({"query": query}), {"ok": True, "articles": [], "guidance": NOTHING_FOUND})

    def test_a_request_names_either_a_query_or_an_article(self):
        library = HelpLibrary.load(write_library(self.folder, SAMPLE))
        for args in (
            {},
            {"query": None, "article": None},
            {"query": "camera", "article": "alpha"},
            {"query": "   "},
            {"query": "camera " * 50},
            {"query": 5},
            {"article": "delta"},
            {"topic": "camera"},
        ):
            with self.subTest(args=args), self.assertRaises(ConfigError):
                library.lookup(args)

    def test_editorial_review_dates_do_not_block_runtime_help(self):
        for date in (None, "", "yesterday"):
            with self.subTest(date=date):
                path = self.folder / "alpha.md"
                path.write_text(article_text("alpha", related="beta", header={"last_reviewed": date}), encoding="utf-8")
                self.assertEqual(HelpArticle.parse(path).short_answer, "Alpha in short.")

    def test_a_broken_article_stops_the_library_from_loading(self):
        cases = {
            "missing field": article_text("delta", related="alpha", header={"title": None}),
            "unknown field": article_text("delta", related="alpha", header={"author": "someone"}),
            "id is not the file name": article_text("delta", related="alpha", header={"id": "epsilon"}),
            "empty keywords": article_text("delta", related="alpha", keywords=""),
            "unknown related": article_text("delta", related="alpha, omega"),
            "related to itself": article_text("delta", related="delta"),
            "no short answer": article_text("delta", related="alpha").replace("## Short answer", "## Summary"),
            "two short answers": article_text("delta", related="alpha", body="## Short answer\n\nAgain.\n"),
            "no header": "## Short answer\n\nNothing above.\n",
            "repeated field": article_text("delta", related="alpha").replace("title:", "keywords: again\ntitle:"),
        }
        for case, text in cases.items():
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ConfigError):
                    HelpLibrary.load(write_library(Path(directory), {**SAMPLE, "delta": text}))
        with self.assertRaisesRegex(ConfigError, "missing"):
            HelpLibrary.load(self.folder / "absent")
        with self.assertRaisesRegex(ConfigError, "at least one"):
            HelpLibrary.load(self.folder)
        # The tool and an empty answer send the model to the overview.
        with self.assertRaisesRegex(ConfigError, "overview"):
            HelpLibrary.load(write_library(self.folder, {name: text for name, text in SAMPLE.items() if name != "overview"}))

    def test_windows_line_endings_read_the_same(self):
        unix, windows = self.folder / "unix", self.folder / "windows"
        unix.mkdir()
        windows.mkdir()
        write_library(unix, SAMPLE)
        write_library(windows, {name: text.replace("\n", "\r\n") for name, text in SAMPLE.items()})
        self.assertEqual(HelpArticle.parse(unix / "gamma.md"), HelpArticle.parse(windows / "gamma.md"))


class CompanionWiringTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)

    def tools(self, guide=None):
        return CompanionTools(RemoteCamera(None, can_record=True, can_track=True, can_settings=True), "Mochi", guide=guide)

    def test_the_guide_is_a_tool_and_an_instruction_only_when_the_product_has_one(self):
        self.assertIn("app_help", CAMERA_TOOL_NAMES)  # The realtime runner hands it to the companion.
        plain = self.tools()
        self.assertNotIn("app_help", {tool.name for tool in plain.catalog([])})
        self.assertNotIn("app_help", plain.instructions("on-demand"))
        with self.assertRaisesRegex(ConfigError, "no guide"):
            plain.run("app_help", {"query": "camera"})
        guided = self.tools(HelpLibrary.load(write_library(self.folder, SAMPLE)))
        self.assertIn("app_help", {tool.name for tool in guided.catalog([])})
        instructions = guided.instructions("off")
        self.assertIn("app_help", instructions)
        self.assertIn("never start talking just to suggest", instructions)
        outcome = guided.run("app_help", {"article": "beta"})
        self.assertEqual(outcome.result["articles"][0]["id"], "beta")
        self.assertIsNone(outcome.image)

    def test_the_realtime_runner_answers_it_with_vision_off_until_the_conversation_ends(self):
        with temp_home():
            config = Config.load()
            tools = self.tools(HelpLibrary.load(write_library(self.folder, SAMPLE)))
            runner = ToolRunner(
                config, RecordingBody(config, time_scale=0), FakeOut(), companion=tools, vision=VisionState("off")
            )
            self.assertEqual(runner.run("app_help", {"query": "camera"}).result["articles"][0]["id"], "alpha")
            # A mistake comes back to the model as ok false, like any other tool's.
            self.assertFalse(runner.run("app_help", {"article": "delta"}).result["ok"])
            tools.close()
            self.assertFalse(runner.run("app_help", {"query": "camera"}).result["ok"])

    def test_the_product_profile_hands_its_guide_to_the_server(self):
        (self.folder / "guide").mkdir()
        write_library(self.folder / "guide", SAMPLE)
        profile_path = self.folder / "profile.json"
        profile = {
            "name": "recorder",
            "version": "0.1.0",
            "engine_version": __version__,
            "description": "Fixture product",
            "toolset": "recording",
            "persona": "buddy",
            "default_name": "Fixture",
            "instructions": {"en": "Product instructions", "es": "Instrucciones del producto"},
            "help": "guide",
            "app_languages": ["English", "Spanish"],
        }
        profile_path.write_text(json.dumps(profile), encoding="utf-8")
        product = ProductProfile.load(profile_path)
        self.assertEqual(product.help, self.folder / "guide")
        with temp_home(), patch("opticnerve.commands.companion.cmd_companion", return_value=0) as handler:
            self.assertEqual(cli.main(["start", "--gateway"], product=product), 0)
            config = handler.call_args.args[0]
            self.assertEqual(config.product_help, str(self.folder / "guide"))
            server = CompanionServer(config, "t" * 40, None, brains=[BRAIN])
            self.assertEqual(sorted(server.guide.articles), ["alpha", "beta", "gamma", "overview"])
            # The app's languages come from the product, never from the engine.
            product_guidance = server.guide.lookup({"article": "alpha"})["guidance"]
            self.assertEqual(product_guidance, guidance(("English", "Spanish")))
            self.assertIn("Spanish", product_guidance)
            self.assertNotIn("Spanish", guidance(("English",)))
            (self.folder / "guide" / "beta.md").write_text("## Short answer\n\nNo header.\n", encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "header"):
                CompanionServer(config, "t" * 40, None, brains=[BRAIN])
        profile_path.write_text(json.dumps({**profile, "help": "absent"}), encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "help folder is missing"):
            ProductProfile.load(profile_path)
        for invalid in ("", " ", 5):  # An empty name would be the profile's own folder.
            profile_path.write_text(json.dumps({**profile, "help": invalid}), encoding="utf-8")
            with self.subTest(help=invalid), self.assertRaisesRegex(ConfigError, "help names a folder"):
                ProductProfile.load(profile_path)
        for invalid in (["Spanish", "English"], ["English", "English"], ["English", " "], ["English", 5], [], "English"):
            profile_path.write_text(json.dumps({**profile, "app_languages": invalid}), encoding="utf-8")
            with self.subTest(app_languages=invalid), self.assertRaisesRegex(ConfigError, "app_languages"):
                ProductProfile.load(profile_path)
        # Without a guide, a plain engine companion has no help tool, and no app languages to mention.
        without = {key: value for key, value in profile.items() if key not in {"help", "app_languages"}}
        profile_path.write_text(json.dumps(without), encoding="utf-8")
        self.assertIsNone(ProductProfile.load(profile_path).help)
        profile_path.write_text(json.dumps({**without, "app_languages": ["English"]}), encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "app_languages"):
            ProductProfile.load(profile_path)


if __name__ == "__main__":
    unittest.main()
