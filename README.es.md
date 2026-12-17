# Opticnerve

**El nervio óptico entre una cámara y un cerebro de IA.**

[English](README.md) · **Español** · [日本語](README.ja.md) · [한국어](README.ko.md) · [Deutsch](README.de.md)

Los modelos de IA ya pueden mirar una imagen y mantener una conversación hablada. Meter uno dentro de una cámara de verdad exige mucha fontanería: flujos de vídeo y audio, una cabeza motorizada que tiene que pararse siempre, un altavoz al que llegan pocas herramientas, el eco de la propia voz de la IA, saber cuándo alguien le está hablando, una memoria y la privacidad de la gente que hay en la habitación. Opticnerve es un motor abierto en Python que hace ese trabajo, para que la IA que elijas pueda ver, oír, hablar y moverse a través de una cámara tuya.

Funciona en tu ordenador como herramienta de línea de comandos y como servidor MCP. Es libre y de código abierto, con licencia MIT, sin cuenta ni servicio en la nube propios. Los proveedores de IA que actives usan tus propias cuentas, y los sonidos, gestos, juegos y comportamientos de mascota de la cámara funcionan sin ninguna IA.

**Estado:** 0.3.0, una de las primeras versiones públicas. Los comandos y la API de Python aún pueden cambiar, y por eso los productos hechos con Opticnerve fijan una versión exacta.

## Para quién es

- **Quieres darle un cuerpo a tu agente de IA.** Conecta Claude Code, Codex, Claude Desktop o Grok Build por MCP. El agente puede echar un vistazo nuevo, girar la cámara, asentir, hablar por el altavoz de la cámara y escuchar lo que pasa en la habitación.
- **Estás construyendo algo con una cámara y una IA.** El control de la cámara, el oído, la voz, la visión, la memoria y el bucle de conversación ya están aquí, con pruebas que funcionan sin hardware. Tu proyecto pone su propio nombre, personalidad, instrucciones y app.
- **Tienes una cámara motorizada Tapo y te gusta trastear.** Conviértela en una mascota de escritorio con sus propios sonidos, gestos y juegos de grupo, y dale una voz de verdad cuando te apetezca.

## Hecho con Opticnerve

Dos proyectos del mismo autor usan Opticnerve como motor. Si prefieres un producto terminado a un kit de herramientas, empieza por uno de ellos:

- [**Jibwing**](https://github.com/jordicor/jibwing-ai-cameraman-for-solo-creators): grábate con una DJI Osmo Pocket 3 mientras una IA en tus auriculares encuadra, graba y hace seguimiento con la cámara. Una app de Android más un servidor que montas tú.
- [**MyCamIsAlive**](https://github.com/jordicor/mycamisalive): un compañero y guardián para casa dentro de una cámara motorizada Tapo. Se gira hacia quien lo llama, conversa, juega, cuida de la casa y llega a conocer a su gente, si esa gente quiere.

Cada uno es un paquete pequeño sobre este motor, con su propio perfil, documentación y app. [Cómo encajan](docs/product-architecture.md) (en inglés).

## Cómo funciona

```mermaid
flowchart LR
    camera["Cámara<br/>Tapo C210 o C200,<br/>DJI Osmo Pocket 3"] <-->|"vídeo, sonido,<br/>cabeza, altavoz"| engine["Opticnerve<br/>en tu ordenador"]
    engine <-->|"MCP, voz en tiempo real,<br/>modelos en la nube o locales"| brain["La IA que elijas<br/>Claude, Gemini, GPT,<br/>Grok, modelos de Ollama"]
    project["Tu proyecto<br/>(o Jibwing, MyCamIsAlive)"] -->|"perfil, comandos"| engine
```

La cámara es el cuerpo y el modelo de IA es el cerebro. Opticnerve convierte lo que capta la cámara en cosas que un modelo puede usar, como una imagen recién tomada, una transcripción, un nivel de sonido o una cara reconocida, y convierte las decisiones del modelo en movimiento y sonido. Puedes cambiar de cerebro sin tocar el cuerpo.

## Qué hace

### Ve

`look` toma una imagen nueva de la cámara. La detección se hace en tu ordenador: movimiento, caras (YuNet) y reconocimiento (ArcFace) de las personas que se han inscrito ellas mismas. Para grabar, mide la imagen: histogramas, sombras y altas luces, y brillo en una cuadrícula de 3x3. En una cámara motorizada, un barrido panorámico hace un mapa de la habitación y de sus sitios con nombre, así que «mira la puerta» tiene adónde apuntar.

### Oye

El micrófono de la cámara, un micrófono de tu ordenador o un archivo. La voz se pasa a texto en tu ordenador con Whisper (CPU o GPU NVIDIA), en un servidor de tu red, o con ElevenLabs, OpenAI o Deepgram. Una transcripción continua, palabras de activación, la detección de voz y la cancelación de eco y limpieza de ruido locales opcionales (`aec-nvidia` en Windows con RTX) le indican cuándo alguien le está hablando.

### Habla

Por el propio altavoz de la cámara. Sin ninguna clave de API tiene sonidos de criatura procedurales y un balbuceo con una voz única para su nombre. ElevenLabs añade palabras habladas. Para conversar, conecta un modelo de voz en tiempo real (Gemini Live, OpenAI Realtime, GPT-Live, xAI o ElevenLabs Agents): contesta en un segundo más o menos y puedes interrumpirlo, con modelos por turnos, conversación continua dúplex y observaciones visuales proactivas opcionales durante la charla. Las conversaciones largas siguen más allá del límite de sesión de cada proveedor. Las personalidades y las frases de serie están en inglés y en español.

### Se mueve

Giro e inclinación por ONVIF, con casi 30 gestos (asentir, negar, reírse, asomarse con timidez, estornudar...) y emociones que combinan un gesto con un sonido. Cada movimiento termina con una orden de parada, incluso después de un error. Varias cámaras de un mismo lugar funcionan juntas como una sola mascota, y una conversación sigue a su persona de una cámara a la siguiente. A través de la app de Android de Jibwing también maneja una DJI Osmo Pocket 3: giro, inclinación y zoom, grabación y ActiveTrack.

### Piensa con el cerebro que elijas

- **Agentes de IA por MCP:** Claude Code, Codex, Claude Desktop y Grok Build.
- **Voz en tiempo real:** Gemini Live (turnos rápidos, más de 70 idiomas con razonamiento opcional, dúplex continuo y visión proactiva), OpenAI Realtime y GPT-Live, xAI, y ElevenLabs Agents, que puede funcionar con Claude.
- **Tu plan de ChatGPT,** con Sign in with ChatGPT.
- **Modelos locales** en Ollama.

Con `live --mind`, un modelo de visión mira por la cámara cada pocos minutos y decide por su cuenta qué hacer: explorar la habitación, fijarse en la luz, empezar una conversación. El modo mascota no necesita ningún modelo. Te saluda cuando entras, se asoma a lo que se mueve, bosteza cuando se aburre y da las buenas noches cuando se apagan las luces.

### Recuerda, con consentimiento

La memoria es un conjunto de archivos SQLite en tu ordenador: uno por persona, uno por lugar y uno para la mascota. Las personas se inscriben ellas mismas antes de que las reconozca, y cada una puede ver y borrar lo que guarda sobre ella. La cara o la voz de un desconocido se compara en tu ordenador y se descarta. Lo que se dice en un lugar se queda en ese lugar.

## Empieza

**Qué necesitas**

- Un ordenador con Python 3.11+, [uv](https://docs.astral.sh/uv/), git y ffmpeg 5.1 o posterior.
- Una TP-Link Tapo C210 o C200 en tu red, con una **Cuenta de la cámara** creada en la app Tapo (en la app en inglés: cámara → Settings → Advanced Settings → Camera Account).
- Opcional: cuentas en los proveedores de IA que quieras usar.

Probado con las Tapo C210 y C200 y la DJI Osmo Pocket 3. La [guía de hardware](docs/hardware.md) (en inglés) recoge otras cámaras y lo que se sabe de cada una.

**Instálalo y despiértalo**

```bash
git clone https://github.com/jordicor/opticnerve.git && cd opticnerve
uv sync --extra vision --extra mcp
uv run opticnerve setup              # finds the camera; passwords are asked with hidden input
uv run opticnerve go2rtc install     # helper for the camera speaker, checksum-verified
uv run opticnerve go2rtc start
uv run opticnerve doctor --live      # every problem comes with its fix
uv run opticnerve express happy
```

**Dáselo a tu agente**

```bash
uv run opticnerve mcp-config --client claude-code   # or codex, claude-desktop, grok-build
```

Esto muestra lo que tienes que registrar en tu cliente. Añade `--dry-run` para ensayar con una cámara que ni se mueve ni hace ruido.

También puedes dejar que tu agente haga la instalación: pídele *«lee AGENTS.md y configura opticnerve para mi cámara»*. Tus contraseñas no pasan por el chat. O ejecutas `setup` tú mismo, o las escribes en archivos y le das al agente solo sus rutas.

La [guía del hogar](docs/home-guide.es.md) sigue desde aquí: el oído, las conversaciones en directo, la mente interior, los juegos, la memoria y el reconocimiento de personas.

## Cámaras reales, habitaciones reales

Comandos como `move`, `gesture`, `say`, `live` y `companion` giran una cámara o hacen ruido en casa de alguien. Ensaya con `--dry-run` donde exista: el cuerpo registra lo que haría en lugar de hacerlo. Sin cámara, usa archivos: `--video-source loop-file:clip.mp4` y `--audio-source loop-file:voice.wav`.

Avisa a la gente antes de que la cámara escuche o mire. Mantén RTSP, ONVIF, go2rtc, los servidores de voz y Ollama en tu red local, nunca abiertos a internet. Las contraseñas y las claves de API van al llavero de tu sistema operativo o a un archivo privado, escritas sin que se vean en pantalla, nunca en un chat ni en el código.

## Documentación

- [Guía del hogar](docs/home-guide.es.md) ([in English](docs/home-guide.md)): una cámara motorizada como mascota y guardián, paso a paso.
- [Hardware](docs/hardware.md): cámaras, el altavoz y notas sobre firmware.
- [Oído](docs/hearing.md): micrófonos, voz a texto, palabras de activación y un servidor de voz local.
- [Cerebros](docs/brains.md): agentes MCP, tu plan de ChatGPT, Ollama, voz en tiempo real y la mente interior.
- [Personalización](docs/customizing.md): personalidades, gestos, comportamientos y sonidos.
- [Acompañante para la Pocket](docs/companion.md) y [Pocket 3 por USB](docs/pocket3.md): la DJI Osmo Pocket 3 como cuerpo.
- [Conversaciones de voz largas](docs/realtime-continuity.md): cómo una conversación sobrevive a los límites de sesión de los proveedores.
- [Arquitectura de productos](docs/product-architecture.md): cómo construir un producto sobre el motor.
- [AGENTS.md](AGENTS.md): la versión corta y exacta para agentes de IA que programan.

Salvo la guía del hogar, estas guías están en inglés.

## Desarrollo

El motor falla rápido con un mensaje que dice qué hacer, carga las dependencias opcionales solo cuando hacen falta, y sus pruebas usan dispositivos simulados y conexiones a localhost, nunca una cámara física, un proveedor de pago ni tu llavero.

```bash
uv run python -m unittest discover -s . -p "test_*.py" -t .
uv run ruff check opticnerve tests
```

Los errores, las ideas y los pull requests son bienvenidos en [issues](https://github.com/jordicor/opticnerve/issues). Antes, échale un vistazo a [CONTRIBUTING.md](CONTRIBUTING.md).

## Licencia

MIT. Los archivos de modelos mantienen sus propias licencias: YuNet es MIT, y el modelo de reconocimiento ArcFace buffalo_l solo admite uso no comercial. Consulta los [avisos de terceros](THIRD_PARTY_NOTICES.md) y los [detalles de los modelos](docs/home-guide.es.md#licencia).

Opticnerve es un proyecto independiente, sin relación con TP-Link ni con DJI y sin su respaldo. Los nombres de productos y las marcas pertenecen a sus dueños.

## Quién está detrás

**Un laboratorio de OjoCentauri.** OjoCentauri es la división de IA de Acerting Art Inc., con sede en Florida. Opticnerve es obra de [Jordi Cor](https://jordicor.com) · [YouTube](https://youtube.com/@JordiCor) · [LinkedIn](https://www.linkedin.com/in/jordicor/) · [X](https://x.com/jordicor).

Más del laboratorio: [GranSabio](https://gransabio.jordicor.com), además de Aurvek, Axiotheon, KatariShoji y Atagia en [jordicor.com](https://jordicor.com).
