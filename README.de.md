# Opticnerve

**Der Sehnerv zwischen einer Kamera und einem KI-Gehirn.**

[English](README.md) · [Español](README.es.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · **Deutsch**

KI-Modelle können schon heute ein Bild ansehen und sich per Sprache unterhalten. Eines davon in eine echte Kamera zu bringen, erfordert viel Arbeit im Hintergrund: Video- und Audiostreams, einen Schwenk-Neige-Kopf, der jedes Mal anhalten muss, einen Lautsprecher, an den kaum ein Werkzeug herankommt, das Echo der eigenen Stimme der KI, das Erkennen, wann jemand mit ihr spricht, ein Gedächtnis und die Privatsphäre der Menschen im Raum. Opticnerve ist eine offene Python-Engine, die diese Arbeit erledigt, damit die KI deiner Wahl durch eine Kamera, die dir gehört, sehen, hören, sprechen und sich bewegen kann.

Sie läuft auf deinem Computer als Kommandozeilenwerkzeug und als MCP-Server. Sie ist kostenlos und Open Source unter der MIT-Lizenz, ohne eigenes Konto und ohne eigenen Cloud-Dienst. Die KI-Anbieter, die du einschaltest, nutzen deine eigenen Konten, und die Geräusche, Gesten, Spiele und das Haustierverhalten der Kamera funktionieren ganz ohne KI.

**Status:** 0.3.0, eine frühe öffentliche Version. Befehle und die Python-API können sich noch ändern, deshalb legen die Produkte, die auf Opticnerve aufbauen, eine exakte Version fest.

## Für wen es gedacht ist

- **Du willst deinem KI-Agenten einen Körper geben.** Verbinde Claude Code, Codex, Claude Desktop oder Grok Build über MCP. Der Agent kann sich mit einem frischen Bild umsehen, die Kamera drehen, nicken, über den Lautsprecher der Kamera sprechen und in den Raum hineinhören.
- **Du baust etwas mit einer Kamera und einer KI.** Kamerasteuerung, Hören, Stimme, Sehen, Gedächtnis und die Gesprächsschleife sind schon da, mit Tests, die ohne Hardware laufen. Dein Projekt bringt seinen eigenen Namen, seine Persona, seine Anweisungen und seine App mit.
- **Du hast eine schwenkbare Tapo-Kamera und bastelst gern.** Mach daraus ein Schreibtisch-Haustier mit eigenen Geräuschen, Gesten und Partyspielen, und gib ihm eine echte Stimme, wenn dir danach ist.

## Auf Opticnerve gebaut

Zwei Projekte desselben Autors nutzen Opticnerve als Engine. Wenn dir ein fertiges Produkt lieber ist als ein Baukasten, fang mit einem davon an:

- [**Jibwing**](https://github.com/jordicor/jibwing-ai-cameraman-for-solo-creators): Filme dich mit einer DJI Osmo Pocket 3, während eine KI in deinen Kopfhörern mit der Kamera den Bildausschnitt bestimmt, aufnimmt und Motive verfolgt. Eine Android-App plus ein Server, den du selbst betreibst.
- [**MyCamIsAlive**](https://github.com/jordicor/mycamisalive): ein Begleiter und Wächter für dein Zuhause, der in einer schwenkbaren Tapo-Kamera wohnt. Er dreht sich zu dem, der ihn ruft, plaudert, spielt, behält das Haus im Blick und lernt seine Menschen kennen, wenn sie das möchten.

Beide sind kleine Pakete auf Basis dieser Engine, jeweils mit eigenem Profil, eigener Dokumentation und eigener App. [Wie sie zusammenpassen](docs/product-architecture.md) (auf Englisch).

## So funktioniert es

```mermaid
flowchart LR
    camera["Kamera<br/>Tapo C210 oder C200,<br/>DJI Osmo Pocket 3"] <-->|"Video, Ton,<br/>Kopf, Lautsprecher"| engine["Opticnerve<br/>auf deinem Computer"]
    engine <-->|"MCP, Echtzeit-Sprache,<br/>Cloud- oder lokale Modelle"| brain["Die KI deiner Wahl<br/>Claude, Gemini, GPT,<br/>Grok, Ollama-Modelle"]
    project["Dein Projekt<br/>(oder Jibwing, MyCamIsAlive)"] -->|"Profil, Befehle"| engine
```

Die Kamera ist der Körper, das KI-Modell das Gehirn. Opticnerve macht aus den Streams der Kamera etwas, das ein Modell nutzen kann, etwa ein frisches Standbild, ein Transkript, einen Lautstärkepegel oder ein erkanntes Gesicht, und setzt die Entscheidungen des Modells in Bewegung und Ton um. Du kannst das Gehirn wechseln, ohne den Körper anzufassen.

## Was es kann

### Sehen

`look` nimmt ein frisches Standbild von der Kamera auf. Die Erkennung läuft auf deinem Computer: Bewegung, Gesichter (YuNet) und die Wiedererkennung (ArcFace) der Menschen, die sich selbst registriert haben. Fürs Filmen misst Opticnerve ein Bild aus: Histogramme, Schatten und Lichter sowie die Helligkeit in einem 3x3-Raster. Bei einer schwenkbaren Kamera kartiert ein Panorama-Scan den Raum und seine benannten Stellen, sodass „schau zur Tür“ ein echtes Ziel hat.

### Hören

Das Mikrofon der Kamera, ein Mikrofon an deinem Computer oder eine Datei. Die Umwandlung von Sprache in Text läuft auf deinem Computer mit Whisper (CPU oder NVIDIA-GPU), auf einem Server in deinem Netzwerk oder über ElevenLabs, OpenAI oder Deepgram. Ein fortlaufendes Transkript, Aktivierungswörter, Sprachaktivitätserkennung sowie optionale lokale Echounterdrückung und Rauschunterdrückung (`aec-nvidia` unter Windows mit RTX) zeigen der Kamera, wann jemand mit ihr spricht.

### Sprechen

Über den eigenen Lautsprecher der Kamera. Ohne API-Schlüssel hat sie prozedural erzeugte Kreaturenlaute und ein Gebrabbel mit einer Stimme, die für jeden Namen anders klingt. Mit ElevenLabs spricht sie echte Worte. Für ein Gespräch verbindest du ein Echtzeit-Sprachmodell (Gemini Live, OpenAI Realtime, GPT-Live, xAI oder ElevenLabs Agents): Es antwortet in etwa einer Sekunde, und du kannst es unterbrechen – mit rundenbasierten Modellen, kontinuierlichem Vollduplex-Gespräch und optionalen proaktiven visuellen Beobachtungen während des Gesprächs. Lange Gespräche laufen über das Sitzungslimit des jeweiligen Anbieters hinaus weiter. Die Personas und die eingebauten Sätze gibt es auf Englisch und Spanisch.

### Bewegen

Schwenken und Neigen über ONVIF, mit fast 30 Gesten (Nicken, Kopfschütteln, Kichern, schüchternes Hervorlugen, Niesen...) und Emotionen, die eine Geste mit einem Geräusch verbinden. Jede Bewegung endet mit einem Stoppbefehl, auch nach einem Fehler. Mehrere Kameras an einem Ort laufen zusammen als ein einziges Haustier, und ein Gespräch folgt seiner Person von einer Kamera zur nächsten. Über die Android-App von Jibwing steuert Opticnerve auch eine DJI Osmo Pocket 3: Schwenken, Neigen und Zoomen, Aufnahme und ActiveTrack.

### Denken mit dem Gehirn deiner Wahl

- **KI-Agenten über MCP:** Claude Code, Codex, Claude Desktop und Grok Build.
- **Echtzeit-Sprache:** Gemini Live (schnelle Wechsel, über 70 Sprachen mit optionalem Reasoning, kontinuierliches Duplex und proaktives Sehen), OpenAI Realtime und GPT-Live, xAI sowie ElevenLabs Agents, das auch mit Claude laufen kann.
- **Dein ChatGPT-Plan,** über Sign in with ChatGPT.
- **Lokale Modelle** in Ollama.

Mit `live --mind` schaut ein Vision-Modell alle paar Minuten durch die Kamera und entscheidet selbst, was zu tun ist: den Raum erkunden, das Licht bemerken, ein Gespräch beginnen. Der Haustiermodus braucht überhaupt kein Modell. Das Haustier begrüßt dich, wenn du hereinkommst, lugt nach allem, was sich bewegt, gähnt, wenn ihm langweilig ist, und sagt gute Nacht, wenn das Licht ausgeht.

### Erinnern, mit Einverständnis

Das Gedächtnis besteht aus SQLite-Dateien auf deinem Computer: eine pro Person, eine pro Ort und eine für das Haustier. Menschen registrieren sich selbst, bevor sie erkannt werden, und alle können sehen und löschen, was über sie gespeichert ist. Das Gesicht oder die Stimme einer fremden Person wird auf deinem Computer verglichen und verworfen. Was an einem Ort gesagt wird, bleibt an diesem Ort.

## Loslegen

**Was du brauchst**

- Einen Computer mit Python 3.11+, [uv](https://docs.astral.sh/uv/), git und ffmpeg 5.1 oder neuer.
- Eine TP-Link Tapo C210 oder C200 in deinem Netzwerk, mit einem Kamerakonto, das du in der Tapo-App angelegt hast (in der englischen App: camera → Settings → Advanced Settings → Camera Account).
- Optional: Konten bei den KI-Anbietern, die du nutzen willst.

Getestet mit der Tapo C210 und C200 und der DJI Osmo Pocket 3. Der [Hardware-Leitfaden](docs/hardware.md) (auf Englisch) listet weitere Kameras auf und sagt, was über jede bekannt ist.

**Installieren und aufwecken**

```bash
git clone https://github.com/jordicor/opticnerve.git && cd opticnerve
uv sync --extra vision --extra mcp
uv run opticnerve setup              # finds the camera; passwords are asked with hidden input
uv run opticnerve go2rtc install     # helper for the camera speaker, checksum-verified
uv run opticnerve go2rtc start
uv run opticnerve doctor --live      # every problem comes with its fix
uv run opticnerve express happy
```

**An deinen Agenten übergeben**

```bash
uv run opticnerve mcp-config --client claude-code   # or codex, claude-desktop, grok-build
```

Das zeigt dir, was du in deinem Client eintragen musst. Mit `--dry-run` probst du mit einer Kamera, die sich nicht bewegt und keinen Ton von sich gibt.

Du kannst die Einrichtung auch deinem Agenten überlassen. Bitte ihn: *„Lies AGENTS.md und richte opticnerve für meine Kamera ein.“* Deine Passwörter landen dabei nicht im Chat. Entweder führst du `setup` selbst aus, oder du schreibst sie in Dateien und gibst dem Agenten nur deren Pfade.

Der [Leitfaden für zu Hause](docs/home-guide.md) (auf Englisch) knüpft hier an: Hören, Live-Gespräche, der innere Geist, Spiele, Gedächtnis und das Erkennen von Personen.

## Echte Kameras, echte Räume

Befehle wie `move`, `gesture`, `say`, `live` und `companion` drehen eine Kamera oder machen Geräusche in jemandes Zuhause. Mach mit `--dry-run` einen Probelauf, wo es die Option gibt: Der Körper zeichnet auf, was er tun würde, statt es zu tun. Ohne Kamera nimmst du Dateien: `--video-source loop-file:clip.mp4` und `--audio-source loop-file:voice.wav`.

Sag den Leuten Bescheid, bevor die Kamera zuhört oder hinschaut. Halte RTSP, ONVIF, go2rtc, Sprachserver und Ollama in deinem lokalen Netzwerk und mach sie nie aus dem Internet erreichbar. Passwörter und API-Schlüssel kommen in den Schlüsselbund deines Betriebssystems oder in eine private Datei, verdeckt eingegeben, nie in einen Chat oder in den Code.

## Dokumentation

- [Leitfaden für zu Hause](docs/home-guide.md) ([auf Spanisch](docs/home-guide.es.md)): eine schwenkbare Kamera als Haustier und Wächter, Schritt für Schritt.
- [Hardware](docs/hardware.md): Kameras, der Lautsprecher und Hinweise zur Firmware.
- [Hören](docs/hearing.md): Mikrofone, Umwandlung von Sprache in Text, Aktivierungswörter und ein lokaler Sprachserver.
- [Gehirne](docs/brains.md): MCP-Agenten, dein ChatGPT-Plan, Ollama, Echtzeit-Sprache und der innere Geist.
- [Anpassen](docs/customizing.md): Personas, Gesten, Verhalten und Geräusche.
- [Pocket-Companion](docs/companion.md) und [Pocket 3 per USB](docs/pocket3.md): die DJI Osmo Pocket 3 als Körper.
- [Lange Sprachgespräche](docs/realtime-continuity.md): wie ein Gespräch die Sitzungslimits der Anbieter überdauert.
- [Produktarchitektur](docs/product-architecture.md): ein Produkt auf der Engine bauen.
- [AGENTS.md](AGENTS.md): die kurze, exakte Fassung für KI-Coding-Agenten.

Die Anleitungen sind auf Englisch (den Leitfaden für zu Hause gibt es auch auf Spanisch).

## Entwickeln

Die Engine bricht früh mit einer Meldung ab, die sagt, was zu tun ist (Fail Fast), lädt optionale Abhängigkeiten erst, wenn sie gebraucht werden, und ihre Tests nutzen simulierte Geräte und Verbindungen zu localhost, nie eine echte Kamera, einen kostenpflichtigen Anbieter oder deinen Schlüsselbund.

```bash
uv run python -m unittest discover -s . -p "test_*.py" -t .
uv run ruff check opticnerve tests
```

Fehler, Ideen und Pull Requests sind in den [Issues](https://github.com/jordicor/opticnerve/issues) willkommen. Wirf vorher einen Blick in [CONTRIBUTING.md](CONTRIBUTING.md).

## Lizenz

MIT. Modelldateien behalten ihre eigenen Lizenzen: YuNet steht unter MIT, und das ArcFace-Erkennungsmodell buffalo_l ist nur für die nicht kommerzielle Nutzung lizenziert. Siehe die [Hinweise zu Drittanbietern](THIRD_PARTY_NOTICES.md) und die [Details zu den Modellen](docs/home-guide.md#license).

Opticnerve ist ein unabhängiges Projekt, weder mit TP-Link oder DJI verbunden noch von ihnen unterstützt. Produktnamen und Marken gehören ihren jeweiligen Inhabern.

## Wer dahintersteht

**Ein Labor von OjoCentauri.** OjoCentauri ist die KI-Sparte von Acerting Art Inc. mit Sitz in Florida. Opticnerve wird von [Jordi Cor](https://jordicor.com) entwickelt. [YouTube](https://youtube.com/@JordiCor) · [LinkedIn](https://www.linkedin.com/in/jordicor/) · [X](https://x.com/jordicor)

Mehr aus dem Labor: [GranSabio](https://gransabio.jordicor.com), dazu Aurvek, Axiotheon, KatariShoji und Atagia auf [jordicor.com](https://jordicor.com).
