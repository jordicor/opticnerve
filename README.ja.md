# Opticnerve

**カメラと AI の脳をつなぐ視神経。**

[English](README.md) · [Español](README.es.md) · **日本語** · [한국어](README.ko.md) · [Deutsch](README.de.md)

AI モデルは、もう画像を見て、声で会話できます。でも、それを本物のカメラの中に入れるには、たくさんの裏方の配線作業が必要です。映像と音声のストリーム、毎回きちんと止まらなければならないパン・チルトのヘッド、ほとんどのツールが扱えないスピーカー、AI 自身の声のエコー、誰かが話しかけているかどうかの判断、記憶、そして部屋にいる人たちのプライバシー。Opticnerve はその作業を引き受けるオープンな Python エンジンです。あなたが選んだ AI が、あなたのカメラを通して見て、聞いて、話して、動けるようにします。

あなたのコンピューターで、コマンドラインツールと MCP サーバーとして動きます。MIT ライセンスの無料オープンソースで、独自のアカウントやクラウドサービスはありません。有効にした AI プロバイダーはあなた自身のアカウントを使います。カメラの音、ジェスチャー、ゲーム、ペットとしてのふるまいは、AI がなくても動きます。

**ステータス:** 0.3.0、初期の公開リリースです。コマンドや Python API はまだ変わる可能性があります。そのため、Opticnerve の上に作られた製品は、バージョンを厳密に固定しています。

## こんな人に

- **自分の AI エージェントに体を与えたい。** Claude Code、Codex、Claude Desktop、Grok Build を MCP でつなぎます。エージェントは撮りたての画像で様子を見たり、カメラを回したり、うなずいたり、カメラのスピーカーで話したり、部屋の音を聞いたりできます。
- **カメラと AI で何かを作っている。** カメラの制御、聴覚、声、視覚、記憶、会話のループはすでにここにあり、ハードウェアなしで動くテストもそろっています。名前、ペルソナ、指示、アプリは、あなたのプロジェクトが持ち込みます。
- **Tapo のパン・チルトカメラを持っていて、いじるのが好き。** 自分だけの音、ジェスチャー、パーティーゲームを持つデスクのペットにして、気が向いたら本物の声を与えましょう。

## Opticnerve で作られたもの

同じ作者の 2 つのプロジェクトが、Opticnerve をエンジンとして使っています。ツールキットより完成した製品がほしいなら、どちらかから始めてください。

- [**Jibwing**](https://github.com/jordicor/jibwing-ai-cameraman-for-solo-creators): DJI Osmo Pocket 3 で自分を撮影しているあいだ、イヤホンの中の AI がカメラでフレーミング、録画、追尾をします。Android アプリと、自分で動かすサーバーでできています。
- [**MyCamIsAlive**](https://github.com/jordicor/mycamisalive): パン・チルトの Tapo カメラに宿る、家の仲間で見張り番です。呼んだ人のほうを向き、おしゃべりし、遊び、家を見守り、一緒に暮らす人たちが望めば、その人たちのことを知っていきます。

どちらもこのエンジンの上に乗った小さなパッケージで、それぞれ独自のプロファイル、ドキュメント、アプリを持っています。[どう組み合わさっているか](docs/product-architecture.md)（英語）。

## 仕組み

```mermaid
flowchart LR
    camera["カメラ<br/>Tapo C210 または C200、<br/>DJI Osmo Pocket 3"] <-->|"映像、音、<br/>ヘッド、スピーカー"| engine["Opticnerve<br/>あなたのコンピューター上"]
    engine <-->|"MCP、リアルタイム音声、<br/>クラウドまたはローカルのモデル"| brain["あなたが選ぶ AI<br/>Claude、Gemini、GPT、<br/>Grok、Ollama のモデル"]
    project["あなたのプロジェクト<br/>（または Jibwing、MyCamIsAlive）"] -->|"プロファイル、コマンド"| engine
```

カメラが体で、AI モデルが脳です。Opticnerve はカメラのストリームを、撮りたての静止画、文字起こし、音のレベル、認識した顔など、モデルが使えるものに変え、モデルの判断を動きと音に変えます。体に手を加えずに、脳を取り替えられます。

## できること

### 見る

`look` はカメラから新しい静止画を撮ります。検出はあなたのコンピューターで行います。動き、顔（YuNet）、そして自分で登録した人の認識（ArcFace）です。撮影のために画像を測ることもできます。ヒストグラム、シャドウとハイライト、3x3 のグリッドごとの明るさです。パン・チルトカメラでは、パノラマスキャンで部屋とその中の名前つきの場所を地図にするので、「ドアを見て」と言えば実際にそちらを向きます。

### 聞く

カメラのマイク、コンピューターのマイク、またはファイル。音声のテキスト化は、あなたのコンピューター上の Whisper（CPU または NVIDIA GPU）、ネットワーク内のサーバー、または ElevenLabs、OpenAI、Deepgram で行います。連続した文字起こし、ウェイクワード、音声検出、さらに任意で使えるローカルのエコーキャンセルとノイズ除去（Windows RTX の `aec-nvidia`）によって、誰かが話しかけているときがわかります。

### 話す

カメラ自身のスピーカーから話します。API キーがなくても、プロシージャルに作る生き物の音と、名前ごとに違う声でしゃべる、言葉にならないおしゃべり（babble）があります。ElevenLabs を使えば言葉を話します。会話をするなら、リアルタイム音声モデル（Gemini Live、OpenAI Realtime、GPT-Live、xAI、ElevenLabs Agents）をつなぎます。1 秒ほどで答え、話の途中でこちらから割り込むこともでき、ターン制モデル、連続した全二重会話、会話中の任意のプロアクティブな視覚観察にも対応します。長い会話は、各プロバイダーのセッション上限を超えても続きます。ペルソナと組み込みのセリフは英語とスペイン語です。

### 動く

ONVIF でパンとチルトをし、30 近くのジェスチャー（うなずく、首を振る、くすくす笑う、恥ずかしそうにのぞく、くしゃみ…）と、ジェスチャーと音を組み合わせた感情表現があります。どの動きも、エラーのあとでも必ず停止コマンドで終わります。同じ場所にある複数のカメラは 1 匹のペットとして一緒に動き、会話は相手の人についてカメラからカメラへ移ります。Jibwing の Android アプリを通して、DJI Osmo Pocket 3 も操作します。パン、チルト、ズーム、録画、ActiveTrack です。

### 好きな脳で考える

- **MCP でつなぐ AI エージェント:** Claude Code、Codex、Claude Desktop、Grok Build。
- **リアルタイム音声:** Gemini Live（高速なターン制、任意推論つきの 70 以上の言語、連続デュプレックス、プロアクティブビジョン）、OpenAI Realtime と GPT-Live、xAI、そして Claude でも動かせる ElevenLabs Agents。
- **あなたの ChatGPT プラン:** Sign in with ChatGPT で使います。
- **ローカルモデル:** Ollama で動かします。

`live --mind` では、ビジョンモデルが数分おきにカメラから様子を見て、何をするかを自分で決めます。部屋を探検したり、光に気づいたり、会話を始めたりします。ペットモードにはモデルがまったく要りません。あなたが部屋に入るとあいさつし、動くものをのぞき、退屈するとあくびをし、明かりが消えるとおやすみを言います。

### 同意のうえで覚える

記憶はあなたのコンピューター上にある SQLite ファイルの集まりです。人ごとに 1 つ、場所ごとに 1 つ、ペット用に 1 つ。認識されるには本人が自分で登録する必要があり、誰でも自分について保存されている内容を見て、削除できます。知らない人の顔や声は、あなたのコンピューターで照合されたあと破棄されます。ある場所で話されたことは、その場所にとどまります。

## はじめに

**必要なもの**

- Python 3.11 以上、[uv](https://docs.astral.sh/uv/)、git、ffmpeg 5.1 以降が入ったコンピューター。
- ネットワーク上の TP-Link Tapo C210 または C200。Tapo アプリでカメラアカウントを作成しておきます（英語版アプリでは camera → Settings → Advanced Settings → Camera Account）。
- 任意: 使いたい AI プロバイダーのアカウント。

Tapo C210、C200、DJI Osmo Pocket 3 でテストしています。ほかのカメラと、それぞれについてわかっていることは[ハードウェアガイド](docs/hardware.md)（英語）にあります。

**インストールして起こす**

```bash
git clone https://github.com/jordicor/opticnerve.git && cd opticnerve
uv sync --extra vision --extra mcp
uv run opticnerve setup              # finds the camera; passwords are asked with hidden input
uv run opticnerve go2rtc install     # helper for the camera speaker, checksum-verified
uv run opticnerve go2rtc start
uv run opticnerve doctor --live      # every problem comes with its fix
uv run opticnerve express happy
```

**エージェントに渡す**

```bash
uv run opticnerve mcp-config --client claude-code   # or codex, claude-desktop, grok-build
```

これで、クライアントに登録する内容が表示されます。`--dry-run` を付けると、動かず音も出さないカメラでリハーサルできます。

セットアップをエージェントに任せることもできます。「AGENTS.md を読んで、私のカメラ用に opticnerve をセットアップして」と頼んでください。パスワードはチャットに出ません。`setup` を自分で実行するか、パスワードをファイルに書いて、エージェントにはそのパスだけを渡します。

この先は[ホームガイド](docs/home-guide.md)（英語）に続きます。聴覚、ライブ会話、内なる心、ゲーム、記憶、人の認識です。

## 本物のカメラ、本物の部屋

`move`、`gesture`、`say`、`live`、`companion` などのコマンドは、誰かの家でカメラを回したり音を出したりします。使えるところでは `--dry-run` でリハーサルしましょう。体は実際には動かず、何をするかを記録します。カメラがないときはファイルを使います: `--video-source loop-file:clip.mp4` と `--audio-source loop-file:voice.wav`。

カメラが聞いたり見たりする前に、周りの人に伝えてください。RTSP、ONVIF、go2rtc、音声サーバー、Ollama はローカルネットワークの中にとどめ、インターネットには決して公開しないでください。パスワードと API キーは、画面に表示されない入力で、OS のキーリングか非公開のファイルに保存します。チャットやコードには決して入れません。

## ドキュメント

- [ホームガイド](docs/home-guide.md)（[スペイン語版](docs/home-guide.es.md)）: パン・チルトカメラをペット兼見張り番にする手順。
- [ハードウェア](docs/hardware.md): カメラ、スピーカー、ファームウェアのメモ。
- [聴覚](docs/hearing.md): マイク、音声のテキスト化、ウェイクワード、ローカル音声サーバー。
- [脳](docs/brains.md): MCP エージェント、ChatGPT プラン、Ollama、リアルタイム音声、内なる心。
- [カスタマイズ](docs/customizing.md): ペルソナ、ジェスチャー、ふるまい、音。
- [Pocket コンパニオン](docs/companion.md)と [USB 接続の Pocket 3](docs/pocket3.md): 体としての DJI Osmo Pocket 3。
- [長い音声会話](docs/realtime-continuity.md): 会話がプロバイダーのセッション上限を超えて続く仕組み。
- [製品アーキテクチャ](docs/product-architecture.md): エンジンの上に製品を作る方法。
- [AGENTS.md](AGENTS.md): AI コーディングエージェント向けの、短く正確な版。

これらのガイドは英語です（ホームガイドにはスペイン語版もあります）。

## 開発

エンジンは、何をすればよいかを伝えるメッセージを出してすぐに止まり（フェイルファスト）、オプションの依存関係は必要になったときだけ読み込みます。テストはシミュレートしたデバイスと localhost への接続を使い、実物のカメラ、有料プロバイダー、あなたのキーリングには触れません。

```bash
uv run python -m unittest discover -s . -p "test_*.py" -t .
uv run ruff check opticnerve tests
```

バグ、アイデア、プルリクエストは [issues](https://github.com/jordicor/opticnerve/issues) へどうぞ。その前に [CONTRIBUTING.md](CONTRIBUTING.md) に目を通してください。

## ライセンス

MIT。モデルファイルはそれぞれのライセンスに従います。YuNet は MIT、ArcFace buffalo_l 認識モデルは非商用利用に限られます。[サードパーティの表示](THIRD_PARTY_NOTICES.md)と[モデルの詳細](docs/home-guide.md#license)をご覧ください。

Opticnerve は独立したプロジェクトで、TP-Link や DJI とは提携しておらず、その承認も受けていません。製品名と商標はそれぞれの所有者に帰属します。

## 作っている人

**OjoCentauri のラボ。** OjoCentauri はフロリダに拠点を置く Acerting Art Inc. の AI 部門です。Opticnerve は [Jordi Cor](https://jordicor.com) が開発しています。[YouTube](https://youtube.com/@JordiCor) · [LinkedIn](https://www.linkedin.com/in/jordicor/) · [X](https://x.com/jordicor)

ラボのほかのプロジェクト: [GranSabio](https://gransabio.jordicor.com)、そして [jordicor.com](https://jordicor.com) の Aurvek、Axiotheon、KatariShoji、Atagia。
