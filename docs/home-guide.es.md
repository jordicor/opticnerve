# Guía del hogar de Opticnerve

**Dale a tu IA un cuerpecito adorable.** opticnerve convierte una cámara Wi-Fi
motorizada normal y corriente en una mascota de escritorio que mira a su alrededor,
asiente, se ríe, estornuda, pía con su propia voz de criatura, juega contigo y, cuando
quieras, habla con un cerebro de IA de verdad detrás.

<!-- DEMO VIDEO: aquí va el enlace a la demo de YouTube -->

Probada con las **TP-Link Tapo C210** y **C200**, cámaras de interior económicas. Otras Tapo
motorizadas deberían funcionar también; mira la [guía de hardware](hardware.md)
(en inglés, como el resto de la documentación técnica).

[English](home-guide.md) · [Para agentes de IA](../AGENTS.md) · [Hardware](hardware.md) ·
[Oído](hearing.md) · [Cerebros](brains.md) · [Personalizar](customizing.md)

> **Proyecto no oficial, hecho por diversión.** No está afiliado, respaldado ni
> soportado por TP-Link. "Tapo" es una marca de TP-Link y aquí solo se usa para decir
> con qué cámaras funciona. Usa las interfaces locales estándar de la cámara (RTSP,
> ONVIF) junto a los proyectos libres [go2rtc](https://github.com/AlexxIT/go2rtc) y
> [pytapo](https://github.com/JurajNyiri/pytapo), y no usa la nube de TP-Link.

## Qué sabe hacer

- **Lenguaje corporal.** Casi 30 gestos de cabeza (sí, no, risita, mirada tímida,
  estornudo, mareo, periscopio, sorpresa dramática...) y una tabla cerrada de
  emociones que combinan un gesto con un sonido. Los gestos expresivos siempre vuelven
  al punto de partida.
- **Su propia voz, sin claves de API.** Sonidos procedurales monísimos y "balbuceo"
  (al estilo Animal Crossing) generados en tu ordenador, con una voz única según el
  nombre de tu mascota. Si quieres palabras de verdad, cambia a texto a voz con
  ElevenLabs cuando te apetezca.
- **Personalidades.** Cuatro packs de persona, en inglés y en español: `kawaii` (muy mona y
  alegre, apasionada por sus aficiones: chispeante en la charla y detallista y sincera cuando
  algo la entusiasma), `buddy` (charlatán y descarado), `serious` (un
  asistente tranquilo, sin monerías) y `guardian` (una criaturita-robot que cuida la casa:
  curiosa por su entorno, juguetona cuando estás, sobria cuando no hay nadie y en silencio
  de noche). Hacer la tuya es cuestión de minutos.
- **Modo vivo: una mascota que te contesta.** Déjala en marcha: vive como mascota y, en
  cuanto le hablas, te responde en voz alta en más o menos un segundo con un modelo de voz
  en tiempo real (Gemini Live, OpenAI Realtime o GPT-Live, xAI, ElevenLabs Agents), asintiendo y piando mientras habla.
  Cuando dejas de hablar vuelve a ser mascota, hasta la próxima.
- **Una mente interior (opcional).** Con `live --mind`, un modelo con visión (tu plan de
  ChatGPT o un modelo local de Ollama) mira por la cámara cada pocos minutos y decide por
  su cuenta qué hace la mascota: explora y hace un mapa de su habitación, se fija en la luz
  y en el amanecer, por la mañana te cuenta lo que vio y lleva un pequeño diario de la casa
  para su siguiente ejecución.
- **Modo mascota.** Parece viva sin ningún modelo de IA de por medio: te saluda al
  entrar, se asoma a lo que se mueve en el borde de su vista, se aburre y bosteza,
  estornuda de vez en cuando, da las buenas noches al apagar la luz, se queja si le
  tapas los ojos y qué alivio cuando se los destapas.
- **Juegos de fiesta**, arbitrados en local con visión por ordenador: *Un, dos, tres,
  pica pared* y *Estatuas*.
- **El cerebro que prefieras.** Deja que Claude Code, Codex o Claude Desktop usen la
  cámara como cuerpo mediante **MCP**, charla con un modelo local de **Ollama**, prueba
  la **voz en tiempo real** de baja latencia (Gemini Live, OpenAI Realtime, GPT-Live, xAI, ElevenLabs Agents) o
  conecta un cerebro externo como [Aurvek](https://github.com/jordicor/Aurvek). Todo
  opcional.
- **Una memoria que aprende, con permiso.** Guarda lo que le pidas y, de quien lo permite,
  aprende de las conversaciones: de cada persona, de cada sitio y de sí misma, como texto en
  tu ordenador. Puedes leerla, buscar, hacerle olvidar o borrarla cuando quieras.
- **Primero lo local.** El vídeo, el audio y el control se quedan en tu red. Los
  servicios en la nube solo se usan si los activas (texto a voz, transcripción,
  modelos en tiempo real).

## Puesta en marcha (unos 10 minutos)

Necesitas [uv](https://docs.astral.sh/uv/getting-started/installation/), ffmpeg 5.1 o posterior y git (el ffmpeg 4.4
de Ubuntu 22.04 es demasiado antiguo: reconocer a las personas necesita `-fps_mode`).

| Sistema | ffmpeg |
|---|---|
| Windows | `winget install --id Gyan.FFmpeg -e` |
| macOS | `brew install ffmpeg` |
| Debian / Ubuntu | `sudo apt install ffmpeg` |

**1. Prepara la cámara en la app Tapo.** Cámara → Ajustes → Ajustes avanzados →
**Cuenta de la cámara** (en la app en inglés: Settings → Advanced Settings → Camera
Account): crea un usuario y una contraseña (no es tu cuenta de TP-Link).
Darle a la cámara una IP fija en el router te facilitará la vida.

**2. Instala y configura:**

```bash
git clone https://github.com/jordicor/opticnerve.git
cd opticnerve
uv sync --extra vision --extra mcp
uv run opticnerve setup
```

Los extras opcionales añaden funciones: `native` (modo privacidad y LED de estado),
`realtime` (charla por voz), `wake` (palabra de activación sin conexión), `local-stt`
(transcripción con CPU o GPU NVIDIA) y `stt-server` (compartir ese transcriptor en tu red).
`uv sync` instala exactamente los extras que le indiques cada vez, así que nombra los que uses, por ejemplo
`uv sync --extra vision --extra mcp --extra native --extra realtime`. Para añadir uno
más tarde sin quitar los demás, usa `--inexact`: `uv sync --inexact --extra native`
(es lo que propone `doctor`).

`setup` busca la cámara en tu red y te pide la cuenta de la cámara (sin mostrarla en
pantalla), opcionalmente tu contraseña de TP-Link (solo hace falta para el altavoz y se
usa en local), el idioma, la persona y el nombre de la mascota. Al final prueba la
conexión. También pregunta dónde guardar las contraseñas: en el almacén de contraseñas
de tu propio ordenador (añade `--extra keyring` a `uv sync`) o en un fichero privado.
Mira [Dónde vive tu configuración](#dónde-vive-tu-configuración).

Si quieres que tu mascota te entienda, elige **On this computer** en el paso opcional
de reconocimiento de voz. Verás un modelo Whisper multilingüe recomendado para tu
equipo y el tamaño de su descarga. Pulsa Intro para probarlo con el audio de ejemplo.
Si reconoce la instrucción, el asistente guarda la elección. También puedes usar un
servidor de tu red, elegir un proveedor en la nube o dejarlo para otro día. Para volver
solo a este paso, ejecuta `uv run opticnerve setup --hearing`.

**3. Compruébalo todo y despiértala:**

```bash
uv run opticnerve go2rtc install     # pequeño ayudante de audio, descargado y con checksum verificado
uv run opticnerve go2rtc start
uv run opticnerve models fetch       # modelos de caras (289 MB): YuNet las encuentra, ArcFace reconoce a quien se inscribe (checksum verificado; licencias al final)
uv run opticnerve doctor --live      # cada problema viene con su solución
uv run opticnerve --language es hatch   # sus primeros momentos en el mundo
uv run opticnerve express happy
uv run opticnerve babble "hola, ¡qué alegría conocerte!"
```

A partir de aquí, `uv run opticnerve --help` lista todos los comandos. Si en el
`setup` elegiste español, ya no necesitas `--language es`.

### Deja que tu agente de IA lo instale

Los agentes de programación pueden instalar y manejar el puente por ti: dile al tuyo
*"lee AGENTS.md e instala opticnerve para mi cámara"*. [AGENTS.md](../AGENTS.md) tiene
los pasos exactos. Tus contraseñas nunca pasan por el chat: o ejecutas tú `setup`, o
las escribes en dos ficheritos y al agente solo le das sus rutas.

## El cuerpo de tu IA: MCP

```bash
uv run opticnerve mcp-config --client claude-code   # o codex, claude-desktop
```

Esto imprime el comando o el fragmento JSON que registra la cámara como servidor MCP.
Ejecútalo en el terminal donde funciona `uv`: el fragmento de Claude Desktop guarda la
ruta completa de `uv` (y, en macOS, tu `PATH`, para que el servidor encuentre ffmpeg).
El agente obtiene herramientas como `look` (una foto recién hecha), `gesture`,
`express`, `say`, `play_sound`, `listen`, `move`, `goto_preset`, `sleep`/`wake` y las
de memoria. Los nombres de gestos, emociones y sonidos son listas cerradas en los
esquemas de las herramientas, así que el modelo no puede mandarle al motor nada raro.
Ensaya con `mcp --dry-run`: nada se mueve ni hace ruido.

## Personas, voz y sonidos

```bash
uv run opticnerve persona-list
uv run opticnerve --persona buddy --language es phrase hello
uv run opticnerve sound-list
uv run opticnerve sound giggle
uv run opticnerve emotion-list
```

Fija los valores por defecto en el `.env` de tu bridge home (`OPTICNERVE_PERSONA`,
`OPTICNERVE_LANGUAGE`, `OPTICNERVE_PET_NAME`, `OPTICNERVE_SPEECH`). Con `OPTICNERVE_SPEECH=voice` y una clave
de ElevenLabs, la mascota dice palabras de verdad; `phrase-build` pre-genera sus
frases para que suenen al instante.

El altavoz de la cámara solo reproduce audio con calidad de teléfono (8 kHz), así que
todos los sonidos están diseñados para esa banda. Para crear tu propia persona, gestos
o comportamientos, mira [docs/customizing.md](customizing.md).

## Modo vivo: la mascota que te contesta

```bash
uv sync --inexact --extra realtime
# pon GEMINI_API_KEY (u OPENAI_API_KEY / XAI_API_KEY) en el .env del bridge home
uv run opticnerve live
```

`live` junta en un solo proceso el modo mascota y un modelo de voz en tiempo real. La
mascota va a lo suyo con sus sentidos locales; cuando alguien le habla, se pausa y
mantiene una conversación hablada con su persona, su memoria, su cabeza y sus sonidos.
Por defecto, el modelo de voz recibe una imagen al abrir la conversación y puede pedir otra
cuando necesite mirar. Usa `--vision off` para empezar solo con audio. Con Gemini Live o GPT-Live
puedes pedirle con tus propias palabras que active o desactive las imágenes. La elección se conserva si vuelves a
hablarle mientras sigue en modo vivo. Tras
`--idle-timeout` segundos sin hablar (20 por defecto) se despide y vuelve a ser mascota,
lista para la siguiente voz.

Gemini usa el modelo configurado o, en su defecto, `gemini-4-live`. Prueba
`live --provider gemini --model gemini-live-1` para hablar por turnos en más de
70 idiomas. Elige `--model gemini-live-duplex-1` para conversación continua
optimizada para inglés. Para la voz full-duplex de OpenAI, usa `live --provider openai-live`
(`gpt-live-1.2` por defecto; añade `--speech-eagerness low|medium|high` para ajustar cuándo
empieza a responder en pausas, o `--transport webrtc --proactive-vision` con
`uv sync --inexact --extra webrtc` para observación con vídeo en directo). La [Pocket 3 por USB](pocket3.md)
usa su propio micrófono y un altavoz Tapo aparte. Cambiar de voz no añade al modo webcam USB los
[controles de grabación por Wi-Fi](companion.md).

Con cualquiera de los tres modelos de Gemini Live — o con `openai-live` `gpt-live-1.2` por
`--transport webrtc` — añade `--proactive-vision` para permitir
observaciones a partir de hasta un fotograma por segundo de la cámara actual
durante la conversación. Tanto Duplex como GPT-Live 1.2 (WebRTC) pueden seguir observando
mientras hablan. Desactivar las imágenes pausa la observación. Mientras observa, el silencio no
cierra la conversación. Se mantienen el límite por sesión y el diario, así que
el consumo puede ser mayor. No activa el modo guardián ni los juegos y no se
puede combinar con `--mute` o `--discreet`.

Comprueba el estado de la cámara antes de fiarte de una respuesta hablada. En tres
pruebas con cámaras simuladas, Gemini Live Duplex 1 omitió la acción solicitada. El proveedor
aceptó la imagen inicial. Para GPT-Live 1.2 se verificaron por sonda sintética WebSocket y
vídeo H.264 en directo por WebRTC; siguen pendientes las pruebas atendidas de cámara, acústica
y grabación en equipos reales tanto para los nuevos modelos de Gemini como para GPT-Live 1.2.

- El audio de la sala solo va al proveedor durante una conversación, que se abre al oír
  una voz en local. Límites de gasto: `OPTICNERVE_REALTIME_MAX_MINUTES` por conversación y
  `OPTICNERVE_REALTIME_DAILY_MINUTES` al día; cuando se gastan los del día, sigue como mascota.
- Sin conversaciones durante `OPTICNERVE_QUIET_HOURS`.
- El plan de ChatGPT (Sign in with ChatGPT) no incluye la voz en tiempo real: OpenAI
  necesita una clave de API. Para vigilar solo con el plan, sin voz, mira
  [`live --mute`](#vigilancia-en-silencio-live---mute).
- `OPTICNERVE_SPEAKER_VOLUME` (de 1 a 100) ajusta lo fuerte que suena; `OPTICNERVE_MIC_GAIN_DB` ayuda
  si no se entera cuando hablas normal.
  Durante una conversación en vivo puedes pedirle que hable más bajo o más alto: el nivel
  queda guardado para los siguientes arranques de esa cámara. También puedes pedirle que gire
  con soniditos o en silencio.
- Para una película o una sala tranquila, `live --discreet --open-on name` elimina los sonidos
  ambientales y los movimientos ociosos, y solo abre conversaciones al oír su nombre (requiere
  STT local). Sigue contestándote en voz alta. `--discreet` no se combina con `--greet` ni `--mute`.
- Al arrancar "entra en su cuerpo": un sonidito mágico y un estirón de un extremo a otro de
  su giro (`--arrival subtle` hace el estirón despacio y en silencio, `--arrival none` se lo
  salta). En horas de silencio, siempre en silencio.
- Una voz abre una conversación solo si va con ella (`--open-on attention`, por defecto):
  alguien mira a la cámara mientras habla, o dice su nombre (el nombre necesita un STT local:
  `OPTICNERVE_STT_URL` o local-whisper). Las charlas de la casa que no van con ella no abren nada;
  `--open-on voice` abre con cualquier voz.
- Mira a quien le habla. Las caras se buscan en local en cada fotograma (YuNet, unos pocos
  milisegundos) y durante la conversación la cabeza mantiene en el
  centro la cara de esa persona (no la de quien pasa por detrás), y vuelve a ella cinco
  segundos después de mirar otra cosa. Anticipa el retraso del vídeo a partir del movimiento reciente
  de la persona y mantiene la predicción hasta dos segundos al perder su perfil; se detiene si el vídeo
  o la posición de la cabeza no son fiables. Si no está a la vista, `find_person` gira por la habitación
  y para en la primera cara (con `--mind`, su cerebro ayuda cuando no se ve ninguna cara, por
  ejemplo de espaldas).
- Conoce a quien se inscribe: `people add NOMBRE` (la persona mira a la cámara, sola, unos
  segundos; `--role owner` una vez, miembros por defecto, `--place` donde está en casa; se
  toma hasta el doble de muestras y se queda con las más nítidas). `people add NOMBRE --again` añade otro
  aspecto suyo (la visión nocturna de la cámara, con gafas). Sus plantillas de cara se quedan
  en `people/` del bridge home; la conversación empieza sabiendo a quién ve la cámara, por los
  últimos fotogramas clave del flujo principal (nítidos al otro lado del salón y casi gratis
  de decodificar), que votan: reconoce a alguien cuando está claro en la mayoría y con margen
  sobre cualquier otra persona inscrita (un padre y un hijo), y dice «quizá» cuando no está
  segura (puede preguntar, y mientras tanto no cuenta nada personal); la misma cara dos veces
  (un espejo) cuenta una. Cualquier otra persona es una invitada, y si solo hay invitadas a la
  vista las conversaciones de ese sitio se quedan fuera. `people list` las muestra,
  `people delete NOMBRE --yes` las borra junto con lo que le dijeron a la mascota; `"recognize_people": false` en un perfil de cámara,
  o `OPTICNERVE_RECOGNIZE_PEOPLE=false` para todas, lo apaga.
- Cada conversación empieza sabiendo la hora, su humor, lo último que vio su mente, lo que se
  habló en las últimas conversaciones (una conversación cortada por su límite de tiempo
  sigue donde iba), hacia dónde mira y lo que ha visto por la casa; puede girarse hacia un
  sitio con `look_at` y hacer una foto con `look` (las dos al instante: leen el vídeo que ya
  tiene). También puede buscar en internet el tiempo, noticias o un dato del que no está
  segura: Gemini con Google Search, Grok con su propio buscador y OpenAI a través de tu plan de
  ChatGPT si has iniciado sesión.
- Recuerda las conversaciones: lo último que se dijo, palabra por palabra, un resumen que se
  va actualizando de las anteriores y el tema en el que estabais, en la memoria del sitio de la
  cámara (`places/<sitio>/memory.db` del bridge home, compartida por las cámaras de un sitio;
  `talk show` muestra lo que recordará la próxima conversación y `talk clear --yes` lo borra).
- Aprende: con `--mind`, la llamada que resume una conversación también guarda unos pocos datos
  duraderos de la persona que reconoció (si le deja aprender: el dueño por defecto, un miembro
  con `people add --learn conversation` o `people set NOMBRE --learn conversation`), del sitio
  y de sí misma. Una conversación empieza con lo que pueden oír quienes están a la vista: lo que
  una persona contó o dijo solo si todos los reconocidos son esa persona o el dueño y no hay nadie
  más a la vista (un desconocido, o una cara que no se distingue bien); lo que contó un miembro se
  queda en el sitio donde lo dijo, lo del dueño va a todas partes. Durante la charla puede
  `remember`, `recall` (buscar datos antiguos) y `forget` (el dato, sus versiones anteriores y las
  líneas de las que salió), cada vez para quien esté a la vista en ese momento. Una vez por noche,
  en las horas de silencio del sitio (de 02:00 a 05:00 si no tiene), lo consulta con la almohada:
  con `--mind` su cerebro une lo aprendido que dice lo mismo y archiva lo pasajero; como mucho 60
  datos aprendidos de cada persona y sitio siguen activos, el resto se puede seguir buscando
  (`recall` lo recupera). Lo que alguien pidió guardar nunca se toca; `memory sleep` hace una noche
  ahora. `OPTICNERVE_LEARN_FROM_TALK=false` (o
  `"learn_from_talk": false` en un perfil) apaga el aprendizaje.
- Contesta bajito a un susurro: cuando la voz que acaba de oír no tiene tono (un susurro), su
  respuesta suena a un tercio del volumen.
- `--keep-sounds` guarda una grabación corta de cada ruido fuerte (cuatro segundos antes y
  después, nunca durante una conversación con la mascota, aunque puede pillar voces de la
  habitación) en `house/sounds/` durante siete días (uno más antiguo se borra la próxima vez
  que se lee alguno). Pregúntale por la mañana si pasó algo por la noche y te los puede poner,
  solo a gente del sitio a la que reconoce y sin nadie más a la vista; desde la terminal,
  `heard list`, `heard play ID` y `heard clear --yes`.
- Cada personalidad tiene su propia voz de tiempo real (Gemini: Kore para la guardiana), así
  que siempre suena igual; `OPTICNERVE_REALTIME_VOICE` o `--voice` eligen otra.

### La mente interior

Con `live --mind chatgpt --no-house-scan`, la mascota puede mirar alrededor sin guardar fotos nuevas en la panorámica.

```bash
uv run opticnerve chatgpt login            # una vez, para usar tu plan de ChatGPT
uv run opticnerve live --mind chatgpt      # o --mind ollama (OPTICNERVE_OLLAMA_URL, un modelo con visión)
```

Sin `--mind`, la mascota reacciona a lo que percibe y habla cuando le hablan. Con ella,
además, tiene vida propia. Cada 90 segundos (4 minutos en horas de silencio, antes si pasa
algo) la mente recibe la hora real, las horas de silencio, hacia dónde apunta la cabeza,
la luz (color, o la visión nocturna en gris de la cámara), si hay alguien, sus últimas
acciones, su mapa y su diario de la casa, y un fotograma de la cámara. Responde con lo que
ve y como mucho una acción: mirar a algún sitio, un gesto, una emoción, un sonido, rara vez
unas pocas palabras, o una conversación que abre ella (antes gira para buscar a la persona y
habla primero; por la mañana cuenta la noche). `live --mind chatgpt --greet` empieza
buscando a alguien y hablándole.

- El bridge comprueba cada decisión en vez de fiarse: solo gestos, emociones y sonidos
  conocidos, posiciones dentro del giro de la cabeza, nada de sonido ni voz en horas de
  silencio o sin nadie cerca, y muy poca charla por iniciativa propia. Las acciones pasan
  por el modo mascota con prioridad baja, así que se respeta su límite de movimientos y lo
  que percibe va primero.
- Hace guardia en vez de dormir, también cuando la casa está vacía y se aburre: de noche en
  silencio, mirando despacio, y anota en el diario cuándo cambia la luz (por ejemplo, cuando
  el amanecer devuelve el color a la visión nocturna). La primera vez que hay alguien
  después de las horas de silencio, puede contarle la noche en una frase: la luz, sus notas
  y cuándo había alguien a la vista, desde que empezaron las horas de silencio.
- Mira donde pasan cosas: el mapa guarda cuánto merece la pena vigilar cada sitio (una puerta
  o un sofá mucho, una pared lisa nada), y al techo solo mira justo después de un ruido.
- Mapea la casa: `house scan`, o el `scan` de la propia mente, gira la cabeza por toda la
  habitación de un tirón (fuera del límite de movimientos), guarda una foto nítida a
  resolución completa por parada y tu plan de ChatGPT (`gpt-6.2-sol`) nombra lo que hay en
  ellas: puertas, ventanas, el sofá, la mesa... La lente y la cabeza de la cámara están
  medidas, y cada mapeo calcula con las propias fotos hacia dónde miró de verdad cada una, así
  que cada cosa pasa a ser una dirección con un grado de error más o menos y una posición de
  la cabeza: la mascota se gira hacia "el sofá" por su nombre, en su mente y en las
  conversaciones. Con las fotos también compone una panorámica sin costuras para verla. Vigila
  toda la casa, así que la gente que sale en el mapeo se queda: el diario apunta que había
  alguien (nunca quién) y las paradas que tapaba se vuelven a mirar más tarde hasta que se
  ven despejadas (o hasta el siguiente mapeo). Cada mapeo se guarda para la luz en la que se hizo, de día o con la visión
  nocturna de la cámara; de noche, o después de un ruido, `check` recorre sus sitios
  importantes, los compara con el mapeo de la misma luz y enseña al cerebro el antes y el
  después de lo que más cambió (una silla que se cayó, una puerta que se quedó abierta).
- Oye cómo suena la casa: el ruido de fondo y el momento más fuerte del último minuto, de los
  últimos diez minutos y de la última hora, y cuánto sobresalió un ruido.
- Lo que aprende vive en ficheros normales del bridge home: `house/map.json` (lo que vio en
  cada posición de la cabeza), `house/diary.jsonl` y `house/panorama/` (las fotos del mapeo,
  una imagen compuesta con los nombres y los sitios). `house show` los muestra,
  `house clear --yes` los borra, y el mapa y el diario también puedes editarlos a mano.
- Cerebros: `chatgpt` usa `gpt-6-luna` por defecto (unos 3 a 5 segundos por decisión,
  cuidadoso y honesto; gasta uso de tu plan, no una clave de API; `--mind-fast` pide el modo
  Fast del plan, que lo gasta 2,5 veces más rápido). `ollama` funciona con tu
  propia GPU: `qwen3.6:35b-a3b` decide en unos 2 segundos, pero se inventa más cosas.
  `openai` habla con cualquier servidor compatible con OpenAI (LM Studio, llama.cpp,
  vLLM...). Más
  en [docs/brains.md](brains.md#the-inner-mind).

### Vigilancia en silencio: `live --mute`

```bash
uv run opticnerve live --mute --mind chatgpt
```

La misma mascota y la misma mente interior, sin hacer ningún sonido y sin conversaciones, así
que no necesita clave de voz en tiempo real ni cuesta nada por minuto (con `--mind chatgpt`,
solo el uso de tu plan). El altavoz de la cámara no se abre nunca; los sonidos de la mascota y
las palabras de la mente se quedan fuera, y una emoción es solo su gesto. Mueve la cabeza,
lleva su mapa y su diario de la casa y oye la casa como siempre. Una voz para la mascota
(alguien mira a la cámara mientras habla, o dice su nombre con un STT local; `--open-on
voice`: cualquier voz) recibe una respuesta con la cabeza: si la llaman por su nombre,
primero busca a quien la llamó; asiente, mantiene su cara en el centro de la imagen mientras
le hablan, con algún gesto de vez en cuando, y tras `--idle-timeout` segundos de silencio
vuelve a lo suyo. También contesta en horas de silencio (una cabeza no hace ruido), y la mente
se entera de que alguien la llamó. Las opciones de las conversaciones (`--provider`,
`--greet`...) no se aceptan con `--mute`.

## Modo mascota

```bash
uv run opticnerve pet --dry-run      # ensayo: imprime lo que haría
uv run opticnerve pet
uv run opticnerve behavior-list
```

Un pequeño motor de reglas lee sentidos locales baratos (movimiento, caras, nivel de
sonido, oscuridad, objetivo tapado, hora del día), mantiene un estado de ánimo sencillo
(energía, aburrimiento) y elige comportamientos con tiempos de espera y algo de azar,
para que nunca parezca un bucle. Va imprimiendo lo que hace en líneas JSON. Si te has
inscrito como su dueño (`people add NOMBRE --role owner`), te saluda por tu nombre.

- **Horas de silencio** (`OPTICNERVE_QUIET_HOURS=23:00-08:00`): ni sonidos ni movimientos
  ociosos, y se va a dormir. Añade `--privacy-sleep` para que además ponga la cámara en
  modo privacidad mientras duerme en esas horas; entonces se despierta cuando terminan
  o cuando ejecutas `pet-wake`.
- **Límite de movimientos** (`OPTICNERVE_PET_MAX_MOVES_PER_HOUR`, 30 por defecto) para que
  el motor dure.
- La persona `serious` solo conserva las reacciones útiles, sin vida ociosa.
- Las reglas están en [behaviors.json](https://github.com/jordicor/opticnerve/blob/main/opticnerve/data/behaviors.json); cambia o
  añade las tuyas como se explica en [docs/customizing.md](customizing.md).

## Juegos

```bash
uv run opticnerve game list
uv run opticnerve --language es game red-light --kids
uv run opticnerve game statues --music cancion.mp3   # o --music-external para usar tu propio altavoz
```

*Un, dos, tres, pica pared*: la cámara se da la vuelta, canta la frase, se gira y pilla
a quien se mueva. Llega hasta la cámara y tápale los ojos para ganar. Todo se arbitra
en tu ordenador a partir del vídeo de la cámara; no se graba nada salvo que añadas
`--save-replay`. Ponte donde la cámara te vea de la cabeza a los pies, a entre 2 y 6
metros. Si te pillan, sal de la vista de la cámara: los jugadores son anónimos, así que
mientras haya más gente a la vista que jugadores en la partida, esa ronda no se juzga.

*Estatuas*: baila mientras suena la música y quédate quieto cuando pare; quien se mueva,
queda eliminado. Los juegos, la mascota, el modo vivo, la charla en tiempo real y el
daemon de Aurvek con voz se turnan para usar la cámara. Detén el que esté activo antes de empezar otro.
Pulsa Ctrl-C para terminar la partida. Si la cabeza está girada, primero vuelve a mirar a los jugadores.

## Cerebros

| Cerebro | Comando | Necesita |
|---|---|---|
| Agentes MCP (Claude Code, Codex, Claude Desktop...) | `mcp` | el agente |
| Cuenta personal de ChatGPT | `converse --provider chatgpt` | plan compatible de ChatGPT y el extra `chatgpt` |
| Modelo local | `converse` | [Ollama](https://ollama.com) con un modelo con herramientas (y visión, para mirar) |
| La mascota que te contesta | `live` | una clave de API de Gemini, OpenAI o xAI y el extra `realtime` |
| Charla por voz en tiempo real, una conversación | `realtime` | lo mismo que `live` |
| Cerebro externo | `aurvek-converse`, `aurvek-daemon` | un servidor [Aurvek](https://github.com/jordicor/Aurvek) |

La voz en tiempo real (`live` y `realtime`) es experimental: el altavoz y el micrófono de la cámara están a
pocos centímetros, así que por defecto habla por turnos (semidúplex) y puedes interrumpirla
hablando. No se envía nada al proveedor hasta que alguien habla (`--gate voice`, el
valor por defecto), y las sesiones tienen límites de tiempo para que una olvidada no
dispare la factura (`OPTICNERVE_REALTIME_MAX_MINUTES`, `OPTICNERVE_REALTIME_DAILY_MINUTES`).
Pruébala primero con el altavoz y el micro de tu portátil con `realtime --local-audio`,
y ejecuta `probe-echo` una vez con la cámara para que sepa cuánto eco tiene.

Gemini Live Duplex 1 mantiene las mismas comprobaciones locales de apertura. Mientras
conversáis recibe audio continuo, incluso al hablar, y decide cuándo ceder la
palabra. Rechaza `--no-barge-in`. En Windows con una GPU NVIDIA RTX y el SDK de NVIDIA
Audio Effects instalado, `--audio-processing aec-nvidia` reduce el eco y el ruido tanto en
Gemini (16 kHz) como en OpenAI GPT-Live (`openai-live`, remuestreado a 8/16/24 kHz con
interrupción local por VAD y silencio al hablar si pasas `--no-barge-in`; la acústica física
de C210 con GPT-Live + `aec-nvidia` está pendiente de prueba real).
Sin cancelación de eco, usa auriculares o aísla el micrófono del altavoz.
El control semidúplex de otros modelos no cancela el eco.

Detalles: [docs/brains.md](brains.md). Escucha, transcripción y palabras de
activación: [docs/hearing.md](hearing.md).

## Memoria

```bash
uv run opticnerve memory add --about Alex "A Alex le encanta el verde"
uv run opticnerve memory add --about place "La caldera está en el garaje"
uv run opticnerve memory show
uv run opticnerve memory search verde
uv run opticnerve memory forget alex-1
uv run opticnerve memory sleep --mind chatgpt   # lo que 'live' hace cada noche
uv run opticnerve memory clear --yes
```

La memoria de la mascota es texto en ficheros SQLite de tu bridge home, uno por ámbito: cada
persona inscrita (`people/<id>/memory.db`, va donde va ella), cada sitio
(`places/<sitio>/memory.db`, con las conversaciones que se tuvieron allí) y la propia mascota
(`pet/memory.db`). Cada dato guarda quién lo dijo, dónde y cuándo, y si alguien pidió guardarlo o
la mascota lo aprendió. Un dato olvidado deja solo una lápida (un hash, sin texto) para que no
se vuelva a aprender. Nunca imágenes ni audio.

## Dónde vive tu configuración

Tu configuración, contraseñas, perfiles y capturas viven en el **bridge home**, una
carpeta de tu usuario fuera del repositorio (`opticnerve doctor` te dice dónde):
`%LOCALAPPDATA%\opticnerve` en Windows y `~/.config/opticnerve` en macOS y
Linux. Usa `--home RUTA` o `OPTICNERVE_HOME` para usar otra. Si tienes varias cámaras,
descríbelas ahí en `cameras.json` (mira [cameras.example.json](https://github.com/jordicor/opticnerve/blob/main/cameras.example.json)) y
elige una con `--camera NOMBRE`. Pueden funcionar a la vez: un solo `go2rtc start` las sirve
todas (reinícialo después de añadir una cámara) y `live --place NOMBRE` lleva todas las cámaras
de un sitio en un solo proceso. A una voz que oyen varias le contesta la que mejor la oye (su
voz sobre su propio ruido de fondo; alguien mirando a una cámara cuenta más), las otras se la
dejan, y una conversación sigue a su persona de cámara en cámara (la misma persona inscrita
reconocida en la siguiente, la voz oída mucho mejor allí o, si no se reconoce a nadie, el nombre
de la mascota dicho allí): la primera termina sin despedirse y la siguiente continúa con lo que se
dijo. Una conversación con el dueño (reconocido al empezar) puede ver a la vez todas las cámaras
del sitio (`look_everywhere`, una imagen como las pantallas de una portería) y las cámaras de los
otros sitios del dueño (`look_at_place`: «¿hay alguien en la oficina?», solo mientras ve al dueño,
y puede girar antes esa cámara, salvo que un `live` de allí esté usando su cabeza); nunca mientras
haya a la vista alguien a quien la mascota no conoce, y sin las cámaras donde se apagaron las
imágenes (un `live` se lo dice a los otros sitios del mismo bridge home). `"reachable": false`
en un perfil (`OPTICNERVE_REACHABLE=false` para todas las cámaras) impide mirar o girar esa cámara desde
otro sitio. Una cara puede ser una foto o un vídeo, así que esas dos cosas pueden pedir además un PIN
dicho en voz alta: con `pin set` (se teclea oculto dos veces; solo se guarda un hash con sal, en el
almacén de secretos como `OPTICNERVE_OWNER_PIN`) la mascota le pide al dueño que lo diga, una vez por
conversación, antes de cualquiera de ellas; solo comprueba cifras que acaba de oír decir al dueño, un
intento cada vez, y un `live` en marcha nota al momento un `pin set` o un `pin clear`. En lugar de decirlo,
el dueño puede teclearlo en un teclado que la mascota abre en el ordenador donde corre el bridge (botones
para el ratón y un campo para el teclado): ni el modelo ni el proveedor de voz ven un PIN tecleado ahí.
`pin pad` abre ese teclado para probar el PIN. Un PIN dicho en voz alta lo oye quien esté en la habitación, y también el proveedor
de voz; nada más lo guarda (las frases que dijeron un PIN, bueno o malo, quedan fuera de la memoria del
sitio, del log y de una conversación que pasa a otra cámara). Tres intentos fallidos seguidos lo pausan
15 minutos; seis lo bloquean hasta `pin unlock`. `pin status` muestra su estado y `pin clear --yes` lo
quita.

Duplex contrasta el PIN hablado con una transcripción local nueva. Si no hay
reconocimiento de voz local, utiliza el teclado cuando esté disponible.
Las transcripciones pueden llegar tarde o por fragmentos. Si el sistema no
identifica toda la respuesta, puede omitir frases posteriores con números o con
palabras como «un», «una» o «one» en los registros, la memoria y los traspasos
entre cámaras durante el resto de esa conversación.

Cada cámara guarda su propia casa (mapa, diario y panorámica), en
`cameras/NOMBRE/`; su `room` (por defecto, el nombre del perfil) es como la llaman las demás
cámaras del sitio; su `place` (por defecto, el nombre del perfil) guarda las conversaciones y lo que la mascota sabe allí, y su `model` (C210 o C200; `OPTICNERVE_CAMERA_MODEL`
para la cámara del `.env`) elige la lente y la cabeza medidas con las que se hace su
panorámica. Su `timezone` (un nombre IANA como `Europe/Madrid`; `OPTICNERVE_TIMEZONE` para la cámara del
`.env`) es el reloj de su sitio: las horas de silencio, el diario y las horas de las conversaciones lo
siguen, y se guardan con su desfase UTC para que sigan bien en el cambio de hora. Una cámara a la que se llega por una redirección de puertos del router indica en
su perfil los `rtsp_port` y `onvif_port` de fuera. Todas las opciones están documentadas en
[.env.example](https://github.com/jordicor/opticnerve/blob/main/.env.example).

Las contraseñas y las claves de API van a uno de dos almacenes (`OPTICNERVE_SECRET_STORE`):

- `file`: el `.env` del bridge home, en texto plano que solo tú puedes leer. Es el valor
  por defecto.
- `keyring`: el almacén de contraseñas de tu ordenador, ligado a tu usuario (Administrador
  de credenciales de Windows, Llavero de macOS, el llavero de un escritorio Linux; extra
  `keyring`). Las claves de cámara y proveedores salen del `.env`, pero la carpeta puede
  conservar credenciales de ejecución como `runtime/companion.token`. Protege también
  ese directorio y sus copias de seguridad.

```bash
uv run opticnerve secrets show               # dónde está cada secreto, nunca su valor
uv run opticnerve secrets set OPENAI_API_KEY # se teclea sin mostrarse (o --file RUTA)
uv run opticnerve secrets move --to keyring  # los mueve todos y los quita del otro almacén
```

## Desarrollar sin cámara

La mayoría de comandos aceptan medios grabados y un ensayo en seco, así que puedes
trabajar en el tren:

```bash
uv run opticnerve pet --dry-run --video-source loop-file:clip.mp4 --audio-source loop-file:salon.wav
uv run opticnerve game red-light --dry-run --video-source loop-file:jugadores.mp4
uv run opticnerve gesture giggle --dry-run
```

Mira [CONTRIBUTING.md](../CONTRIBUTING.md) para los tests y el estilo.

## Privacidad y seguridad

- Es una mascota, no una cámara de vigilancia. Cuida la casa (se fija en la luz, un ruido
  fuerte, el amanecer) y hace compañía a su gente. Encuentra caras en este ordenador y solo
  reconoce a quien se ha inscrito (`people add`): sus plantillas se quedan aquí, y una cara que
  no coincide con nadie se compara y se descarta. Durante una conversación su cabeza mantiene
  una cara a la vista, y su diario solo apunta que había alguien (cuándo, dónde, cuántos).
- Con la mente interior, los fotogramas van al cerebro que elijas (tu cuenta de ChatGPT o tu
  propio Ollama): uno cada pocos minutos, algunos más cuando busca a alguien o revisa un
  sitio; no se guardan. Un mapeo de la casa (`house scan`, o `live --mind chatgpt` por su
  cuenta salvo con `--no-house-scan`) manda sus fotos a ChatGPT para nombrar los sitios y
  las guarda, con la panorámica, en este ordenador, con quien saliera en ellas. El mapa y el
  diario solo recogen cosas de la casa.
- Mantén la cámara, go2rtc, el servidor de transcripción y Ollama en tu red local o
  VPN. Nunca abras sus puertos a internet. Por defecto, go2rtc solo escucha en este
  ordenador, y su API pide una contraseña que genera el puente y solo responde a lo que
  usan el puente y su visor web.
- `privacy on` detiene el vídeo y el audio de la cámara hasta `privacy off`.
- Avisa a quien esté en la habitación cuando una IA pueda ver u oír a través de la
  cámara.
- Los problemas de seguridad se comunican en privado: [SECURITY.md](../SECURITY.md).

## Solución de problemas

| Problema | Prueba |
|---|---|
| Cualquier cosa | `uv run opticnerve doctor --live` imprime la solución de cada comprobación fallida |
| RTSP no conecta | Tapo solo permite dos de estas tres: grabación en la nube, grabación en microSD y RTSP/ONVIF. Mira eso primero |
| La cámara no suena | `go2rtc status`, luego la contraseña de TP-Link; si sale `401 Unauthorized`, prueba `OPTICNERVE_GO2RTC_TAPO_AUTH=sha256` |
| Los gestos no hacen nada | `ptz-status`; algunas actualizaciones de firmware cambiaron el pan/tilt por ONVIF |
| «ffmpeg on PATH is a Chocolatey shim» (Windows) | ese lanzador dejaría ffmpeg en marcha, ocupando el stream de la cámara: pon primero en el PATH la carpeta del `ffmpeg.exe` real (dentro de `C:\ProgramData\chocolatey\lib\ffmpeg`) o instálalo con `winget install --id Gyan.FFmpeg -e` |
| Fallan `privacy` / `led` | instala el extra `native`, espera unos minutos tras un inicio de sesión fallido (bloqueo temporal) y mira la guía de hardware |
| Ver el error completo | añade `--debug` antes del comando |

## Proyectos relacionados

Hay gente dándoles cuerpo a las IAs de maneras preciosas. Si te gusta esto, échales un
vistazo:

- [embodied-claude](https://github.com/lifemate-ai/embodied-claude) y
  [familiar-ai](https://github.com/lifemate-ai/familiar-ai): Claude con ojos, cuello y
  voz gracias a cámaras Tapo y MCP.
- [Reachy Mini](https://huggingface.co/blog/reachy-mini) y Microduck, de Pollen
  Robotics: robots de escritorio libres y llenos de carácter.
- [lampOS](https://github.com/autonomous-ai/lampOS): una lámpara con IA muy expresiva.

Lo propio de opticnerve es la personalidad sin un modelo de IA de por medio, los
juegos, los sonidos de criatura que no necesitan clave de API y el español como idioma
de primera.

## Licencia

[MIT](../LICENSE). Hecho por diversión por Jordi Cor.

**Licencias de los modelos.** `models fetch` descarga dos modelos de caras de sus fuentes
oficiales; no forman parte de este repositorio y conservan sus propias licencias:

- YuNet (detección de caras, OpenCV Zoo): MIT.
- ArcFace `w600k_r50` del paquete `buffalo_l` de InsightFace (quién es una cara inscrita): **solo
  para uso de investigación no comercial**
  ([licencia de InsightFace](https://github.com/deepinsight/insightface#license)). Este proyecto
  es gratuito y no comercial, y lo usa así. Si usas el bridge en algo comercial, cambia el
  reconocedor (`face-arcface` en `opticnerve/models.py`) por uno cuya licencia lo permita.
