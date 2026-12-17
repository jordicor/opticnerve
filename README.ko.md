# Opticnerve

**카메라와 AI 두뇌를 잇는 시신경.**

[English](README.md) · [Español](README.es.md) · [日本語](README.ja.md) · **한국어** · [Deutsch](README.de.md)

AI 모델은 이미 이미지를 보고 말로 대화할 수 있어요. 하지만 그런 모델을 실제 카메라 안에 넣으려면 눈에 보이지 않는 배선 작업이 많이 필요해요. 영상과 오디오 스트림, 매번 반드시 멈춰야 하는 팬·틸트 헤드, 다룰 수 있는 도구가 거의 없는 스피커, AI 자신의 목소리가 만드는 에코, 누군가 자기에게 말을 거는지 알아차리는 일, 기억, 그리고 방에 있는 사람들의 프라이버시까지요. Opticnerve는 그 작업을 맡아 주는 오픈 Python 엔진이에요. 내가 고른 AI가 내 카메라를 통해 보고, 듣고, 말하고, 움직일 수 있게 해 줘요.

내 컴퓨터에서 명령줄 도구이자 MCP 서버로 실행돼요. MIT 라이선스의 무료 오픈 소스이고, 자체 계정이나 클라우드 서비스는 없어요. 켜 둔 AI 제공업체는 내 계정을 사용하고, 카메라의 소리, 제스처, 게임, 반려동물 같은 행동은 AI 없이도 작동해요.

**상태:** 0.3.0, 초기 공개 릴리스예요. 명령어와 Python API는 아직 바뀔 수 있어서, Opticnerve 위에 만든 제품들은 정확한 버전을 고정해서 써요.

## 이런 분께 맞아요

- **내 AI 에이전트에게 몸을 주고 싶다면.** Claude Code, Codex, Claude Desktop, Grok Build를 MCP로 연결하세요. 에이전트가 방금 찍은 이미지로 주변을 보고, 카메라를 돌리고, 고개를 끄덕이고, 카메라 스피커로 말하고, 방의 소리를 들을 수 있어요.
- **카메라와 AI로 뭔가를 만들고 있다면.** 카메라 제어, 청각, 목소리, 시각, 기억, 대화 루프가 이미 여기 있고, 하드웨어 없이 돌아가는 테스트도 있어요. 이름, 페르소나, 지시문, 앱은 내 프로젝트가 가져오면 돼요.
- **Tapo 팬·틸트 카메라가 있고 이것저것 만져 보는 걸 좋아한다면.** 자기만의 소리, 제스처, 파티 게임을 가진 책상 위 반려동물로 바꾸고, 내키면 진짜 목소리도 줘 보세요.

## Opticnerve로 만든 프로젝트

같은 개발자가 만든 두 프로젝트가 Opticnerve를 엔진으로 써요. 도구 모음보다 완성된 제품을 원한다면 둘 중 하나로 시작하세요.

- [**Jibwing**](https://github.com/jordicor/jibwing-ai-cameraman-for-solo-creators): DJI Osmo Pocket 3로 나를 촬영하는 동안, 이어폰 속 AI가 카메라로 구도를 잡고, 녹화하고, 추적해요. Android 앱과 직접 운영하는 서버로 이루어져 있어요.
- [**MyCamIsAlive**](https://github.com/jordicor/mycamisalive): 팬·틸트 Tapo 카메라 안에 사는 집의 친구이자 지킴이예요. 부르는 사람 쪽으로 돌아보고, 이야기하고, 놀고, 집을 지켜보고, 함께 사는 사람들이 원하면 그 사람들을 알아 가요.

둘 다 이 엔진 위에 얹은 작은 패키지로, 각자의 프로필, 문서, 앱을 가지고 있어요. [서로 어떻게 맞물리는지](docs/product-architecture.md)(영어).

## 작동 방식

```mermaid
flowchart LR
    camera["카메라<br/>Tapo C210 또는 C200,<br/>DJI Osmo Pocket 3"] <-->|"영상, 소리,<br/>헤드, 스피커"| engine["Opticnerve<br/>내 컴퓨터에서 실행"]
    engine <-->|"MCP, 실시간 음성,<br/>클라우드 또는 로컬 모델"| brain["직접 고른 AI<br/>Claude, Gemini, GPT,<br/>Grok, Ollama 모델"]
    project["내 프로젝트<br/>(또는 Jibwing, MyCamIsAlive)"] -->|"프로필, 명령"| engine
```

카메라는 몸이고 AI 모델은 두뇌예요. Opticnerve는 카메라의 스트림을 방금 찍은 정지 이미지, 받아 적은 대화, 소리 크기, 알아본 얼굴처럼 모델이 쓸 수 있는 것으로 바꾸고, 모델의 결정을 움직임과 소리로 바꿔요. 몸은 그대로 두고 두뇌만 바꿀 수 있어요.

## 하는 일

### 봐요

`look`은 카메라에서 새 정지 이미지를 찍어요. 감지는 내 컴퓨터에서 이루어져요. 움직임, 얼굴(YuNet), 그리고 스스로 등록한 사람의 인식(ArcFace)이에요. 촬영을 위해 이미지를 측정하기도 해요. 히스토그램, 섀도와 하이라이트, 3x3 격자별 밝기예요. 팬·틸트 카메라에서는 파노라마 스캔으로 방과 이름 붙은 장소들의 지도를 만들어서, "문 쪽 봐"라고 하면 실제로 그쪽을 향해요.

### 들어요

카메라 마이크, 내 컴퓨터의 마이크, 또는 파일. 음성을 텍스트로 바꾸는 일은 내 컴퓨터의 Whisper(CPU 또는 NVIDIA GPU), 내 네트워크의 서버, 또는 ElevenLabs, OpenAI, Deepgram이 해요. 계속 이어지는 받아쓰기, 웨이크 워드, 음성 감지, 그리고 선택형 로컬 에코 제거·소음 정리(Windows RTX의 `aec-nvidia`)로 누군가 자기에게 말을 거는지 알아차려요.

### 말해요

카메라 자체의 스피커로 말해요. API 키가 없어도 절차적으로 만든 생명체 소리와, 이름마다 다른 목소리로 내는 옹알이가 있어요. ElevenLabs를 쓰면 실제 말을 해요. 대화하려면 실시간 음성 모델(Gemini Live, OpenAI Realtime, GPT-Live, xAI, ElevenLabs Agents)을 연결하세요. 1초쯤 만에 대답하고, 말하는 도중에 내가 끼어들 수도 있으며, 턴 방식 모델, 연속 전이중 대화, 대화 중 선택형 선제 시각 관찰까지 지원해요. 긴 대화는 제공업체마다 있는 세션 한도를 넘어서도 이어져요. 페르소나와 기본 대사는 영어와 스페인어로 되어 있어요.

### 움직여요

ONVIF로 팬과 틸트를 하고, 30개 가까운 제스처(끄덕이기, 고개 젓기, 킥킥 웃기, 수줍게 엿보기, 재채기...)와 제스처에 소리를 짝지은 감정 표현이 있어요. 모든 움직임은 오류가 난 뒤에도 정지 명령으로 끝나요. 같은 장소의 여러 카메라가 한 마리 반려동물처럼 함께 움직이고, 대화는 그 사람을 따라 카메라에서 카메라로 옮겨 가요. Jibwing의 Android 앱을 통해 DJI Osmo Pocket 3도 조작해요. 팬, 틸트, 줌, 녹화, ActiveTrack이에요.

### 내가 고른 두뇌로 생각해요

- **MCP로 연결하는 AI 에이전트:** Claude Code, Codex, Claude Desktop, Grok Build.
- **실시간 음성:** Gemini Live(빠른 턴, 선택형 추론을 지원하는 70개 이상 언어, 연속 듀플렉스, 선제 시각 관찰), OpenAI Realtime과 GPT-Live, xAI, 그리고 Claude로도 돌릴 수 있는 ElevenLabs Agents.
- **내 ChatGPT 요금제:** Sign in with ChatGPT로 써요.
- **로컬 모델:** Ollama에서 돌려요.

`live --mind`를 쓰면 비전 모델이 몇 분마다 카메라로 주변을 보고 무엇을 할지 스스로 정해요. 방을 탐험하고, 빛을 알아차리고, 먼저 대화를 시작하기도 해요. 반려동물 모드에는 모델이 전혀 필요 없어요. 내가 들어오면 인사하고, 움직이는 것을 기웃거리고, 심심하면 하품하고, 불이 꺼지면 잘 자라고 말해요.

### 동의를 받고 기억해요

기억은 내 컴퓨터에 있는 SQLite 파일들이에요. 사람마다 하나, 장소마다 하나, 반려동물용으로 하나예요. 누군가를 알아보려면 그 사람이 먼저 스스로 등록해야 하고, 누구나 자기에 대해 저장된 내용을 보고 지울 수 있어요. 모르는 사람의 얼굴이나 목소리는 내 컴퓨터에서 비교한 뒤 버려요. 한 장소에서 한 말은 그 장소에 남아요.

## 시작하기

**필요한 것**

- Python 3.11+, [uv](https://docs.astral.sh/uv/), git, ffmpeg 5.1 이상이 설치된 컴퓨터.
- 내 네트워크에 연결된 TP-Link Tapo C210 또는 C200. Tapo 앱에서 카메라 계정을 만들어 두세요(영어 앱 기준: camera → Settings → Advanced Settings → Camera Account).
- 선택 사항: 쓰고 싶은 AI 제공업체 계정.

Tapo C210, C200, DJI Osmo Pocket 3로 테스트했어요. 다른 카메라와 각각에 대해 알려진 내용은 [하드웨어 가이드](docs/hardware.md)(영어)에 있어요.

**설치하고 깨우기**

```bash
git clone https://github.com/jordicor/opticnerve.git && cd opticnerve
uv sync --extra vision --extra mcp
uv run opticnerve setup              # finds the camera; passwords are asked with hidden input
uv run opticnerve go2rtc install     # helper for the camera speaker, checksum-verified
uv run opticnerve go2rtc start
uv run opticnerve doctor --live      # every problem comes with its fix
uv run opticnerve express happy
```

**에이전트에게 연결하기**

```bash
uv run opticnerve mcp-config --client claude-code   # or codex, claude-desktop, grok-build
```

이 명령은 클라이언트에 등록할 내용을 보여 줘요. `--dry-run`을 붙이면 움직이지도 소리를 내지도 않는 카메라로 리허설할 수 있어요.

설정을 에이전트에게 맡길 수도 있어요. "AGENTS.md를 읽고 내 카메라에 맞게 opticnerve를 설정해 줘"라고 부탁하세요. 비밀번호는 채팅에 나오지 않아요. `setup`을 직접 실행하거나, 비밀번호를 파일에 적고 에이전트에게는 그 파일 경로만 알려 주면 돼요.

여기서부터는 [홈 가이드](docs/home-guide.md)(영어)로 이어져요. 청각, 실시간 대화, 내면의 마음, 게임, 기억, 사람 알아보기까지 다뤄요.

## 진짜 카메라, 진짜 방

`move`, `gesture`, `say`, `live`, `companion` 같은 명령은 누군가의 집에서 카메라를 돌리거나 소리를 내요. 가능한 곳에서는 `--dry-run`으로 리허설하세요. 몸이 실제로 움직이는 대신 무엇을 했을지 기록해요. 카메라가 없으면 파일을 쓰세요: `--video-source loop-file:clip.mp4`, `--audio-source loop-file:voice.wav`.

카메라가 듣거나 보기 전에 주변 사람들에게 알려 주세요. RTSP, ONVIF, go2rtc, 음성 서버, Ollama는 로컬 네트워크 안에만 두고, 절대 인터넷에 열어 두지 마세요. 비밀번호와 API 키는 화면에 보이지 않게 입력해서 운영체제의 키링이나 비공개 파일에 저장해요. 채팅이나 코드에는 절대 넣지 않아요.

## 문서

- [홈 가이드](docs/home-guide.md)([스페인어판](docs/home-guide.es.md)): 팬·틸트 카메라를 반려동물이자 지킴이로 만드는 단계별 안내.
- [하드웨어](docs/hardware.md): 카메라, 스피커, 펌웨어 메모.
- [청각](docs/hearing.md): 마이크, 음성의 텍스트 변환, 웨이크 워드, 로컬 음성 서버.
- [두뇌](docs/brains.md): MCP 에이전트, ChatGPT 요금제, Ollama, 실시간 음성, 내면의 마음.
- [커스터마이징](docs/customizing.md): 페르소나, 제스처, 행동, 소리.
- [Pocket 컴패니언](docs/companion.md)과 [USB로 연결한 Pocket 3](docs/pocket3.md): 몸으로 쓰는 DJI Osmo Pocket 3.
- [긴 음성 대화](docs/realtime-continuity.md): 대화가 제공업체의 세션 한도를 넘어 이어지는 방식.
- [제품 아키텍처](docs/product-architecture.md): 엔진 위에 제품을 만드는 방법.
- [AGENTS.md](AGENTS.md): AI 코딩 에이전트를 위한 짧고 정확한 버전.

이 가이드는 영어로 되어 있어요(홈 가이드는 스페인어판도 있어요).

## 개발

엔진은 무엇을 해야 할지 알려 주는 메시지와 함께 바로 멈추고(fail fast), 선택 의존성은 필요할 때만 불러와요. 테스트는 시뮬레이션 장치와 localhost 연결을 쓰고, 실제 카메라, 유료 제공업체, 내 키링에는 손대지 않아요.

```bash
uv run python -m unittest discover -s . -p "test_*.py" -t .
uv run ruff check opticnerve tests
```

버그, 아이디어, 풀 리퀘스트는 [issues](https://github.com/jordicor/opticnerve/issues)에 남겨 주세요. 그 전에 [CONTRIBUTING.md](CONTRIBUTING.md)를 한번 읽어 주세요.

## 라이선스

MIT. 모델 파일은 각자의 라이선스를 따라요. YuNet은 MIT이고, ArcFace buffalo_l 인식 모델은 비상업적 용도로만 쓸 수 있어요. [서드파티 고지](THIRD_PARTY_NOTICES.md)와 [모델 세부 정보](docs/home-guide.md#license)를 확인하세요.

Opticnerve는 독립 프로젝트로, TP-Link나 DJI와 제휴하거나 그 보증을 받지 않았어요. 제품명과 상표에 대한 권리는 각 소유자에게 있어요.

## 만든 사람

**OjoCentauri 랩.** OjoCentauri는 플로리다에 있는 Acerting Art Inc.의 AI 부문이에요. Opticnerve는 [Jordi Cor](https://jordicor.com)가 만들어요. [YouTube](https://youtube.com/@JordiCor) · [LinkedIn](https://www.linkedin.com/in/jordicor/) · [X](https://x.com/jordicor)

랩의 다른 프로젝트: [GranSabio](https://gransabio.jordicor.com), 그리고 [jordicor.com](https://jordicor.com)의 Aurvek, Axiotheon, KatariShoji, Atagia.
