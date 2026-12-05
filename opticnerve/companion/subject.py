"""Match one willing subject locally; no names, enrollment, files, or image history."""

from ..errors import ConfigError
from ..models import model_path
from ..pet.faces import MATCH_CLEAR, MATCH_MARGIN, FaceEmbedder, identifiable, sure_face, yunet_detector
from ..pet.senses import require_vision
from .tracking import tracking_box


class SubjectMatcher:
    """Reuse the installed face models, without opening the people's database."""

    def __init__(self):
        self.cv2, self.np = require_vision()
        self.detector = yunet_detector()
        self.embedder = FaceEmbedder(model_path("face-arcface"))

    def _faces(self, jpeg: bytes):
        image = self.cv2.imdecode(self.np.frombuffer(jpeg, dtype=self.np.uint8), self.cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError("The tracking image could not be decoded")
        rows = self.detector.rows(image)
        return image, [row for row in ([] if rows is None else rows) if sure_face(row)]

    @staticmethod
    def _box(image, row):
        height, width = image.shape[:2]
        left, top = max(0.0, float(row[0])), max(0.0, float(row[1]))
        right, bottom = min(width, float(row[0] + row[2])), min(height, float(row[1] + row[3]))
        return tracking_box(
            [(left + right) / (2 * width), (top + bottom) / (2 * height), (right - left) / width, (bottom - top) / height]
        )

    def select(self, jpeg: bytes, box):
        """The single clear face inside the gesture-selected subject's rectangle."""
        cx, cy, width, height = tracking_box(box)
        image, rows = self._faces(jpeg)
        image_height, image_width = image.shape[:2]
        candidates = []
        for row in rows:
            x = float(row[0] + row[2] / 2) / image_width
            y = float(row[1] + row[3] / 2) / image_height
            if cx - width / 2 <= x <= cx + width / 2 and cy - height / 2 <= y <= cy + height / 2:
                candidates.append(row)
        if len(candidates) != 1 or not identifiable(candidates[0]):
            raise ConfigError("Select exactly one clear face looking toward the camera; move closer if needed")
        row = candidates[0]
        return self.embedder(image, row), self._box(image, row)

    def locate(self, jpeg: bytes, reference):
        """Find the reference in this view, refusing a missing or ambiguous match."""
        image, rows = self._faces(jpeg)
        return self._box(image, self._match(image, rows, reference))

    def _match(self, image, rows, reference):
        matches = sorted(
            ((float(reference @ self.embedder(image, row)), row) for row in rows if identifiable(row)),
            key=lambda match: match[0],
            reverse=True,
        )
        if not matches or matches[0][0] < MATCH_CLEAR:
            raise ConfigError("The selected subject's face is not clear in this view; ask them to face the camera")
        if len(matches) > 1 and matches[0][0] - matches[1][0] < MATCH_MARGIN:
            raise ConfigError("More than one face could match the selected subject; ask for a clearer view")
        return matches[0][1]

    @staticmethod
    def _overlaps(face, target):
        left = max(face[0] - face[2] / 2, target[0] - target[2] / 2)
        right = min(face[0] + face[2] / 2, target[0] + target[2] / 2)
        top = max(face[1] - face[3] / 2, target[1] - target[3] / 2)
        bottom = min(face[1] + face[3] / 2, target[1] + target[3] / 2)
        overlap = max(0, right - left) * max(0, bottom - top)
        # The Pocket can return a face feature or a wider head/body box.
        return overlap >= 0.5 * min(face[2] * face[3], target[2] * target[3])

    def verify_tracking(self, jpeg: bytes, reference, state: dict):
        """A visible native target must overlap the selected face in a new local view."""
        if state.get("active") is not True or state.get("subject_visible") is not True:
            raise ConfigError("The camera lost the subject before the face could be checked")
        image, rows = self._faces(jpeg)
        selected = self._match(image, rows, reference)
        face = self._box(image, selected)
        target = tracking_box(state.get("box"))
        if not self._overlaps(face, target):
            raise ConfigError("The Pocket selected a different region from the registered face")
        height, width = image.shape[:2]
        for row in rows:
            if row is selected:
                continue
            other = ((row[0] + row[2] / 2) / width, (row[1] + row[3] / 2) / height, row[2] / width, row[3] / height)
            if self._overlaps(other, target):
                raise ConfigError("More than one detected face overlaps the native target; ask for a separated view")
