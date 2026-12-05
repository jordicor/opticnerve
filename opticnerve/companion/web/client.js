"use strict";
// Injected from the engine's contract when this exact client script is served.
const PROTOCOL_VERSION = __OPTICNERVE_PROTOCOL_VERSION__;
let protocolConfirmed = false;

function requireProtocol(version) {
  if (!Number.isInteger(version) || version !== PROTOCOL_VERSION)
    throw new Error(`Protocol mismatch. This client needs protocol ${PROTOCOL_VERSION}. Reload the matching server release.`);
}

const ui = Object.fromEntries([...document.querySelectorAll("[id]")].map(element => [element.id, element]));
const arrows = [...document.querySelectorAll("[data-direction]")];
let socket, context, microphone, source, worklet;
let ready = false, talking = false, voiceUsed = false, canRecord = false, sequence = 0, shuttingDown = false;
// startSent: the server knows this voice. voiceAttempt grows when a voice is abandoned, so a start that is
// still opening the microphone stops there.
let startSent = false, voiceAttempt = 0;
// What the screen shows; the server owns the conversation itself.
let voice = "off", companion = "", maxMinutes = 0, camera = null, pictureAt = 0, cameraLate = false, brains = [];
const pending = new Map();
const fragment = new URLSearchParams(location.hash.slice(1));
if (fragment.has("token")) {
  ui.token.value = fragment.get("token");
  history.replaceState(null, "", location.pathname);
}

const clock = seconds => {
  const two = value => String(Math.floor(value)).padStart(2, "0");
  return seconds >= 3600 ? `${Math.floor(seconds / 3600)}:${two(seconds / 60 % 60)}:${two(seconds % 60)}` : `${two(seconds / 60)}:${two(seconds % 60)}`;
};
const duration = seconds => {
  const minutes = Math.floor(seconds / 60);
  return minutes >= 60 ? `${Math.floor(minutes / 60)} h ${minutes % 60} min` : `${minutes} min`;
};
const ago = seconds => seconds < 5 ? "just now" : seconds < 60 ? `${seconds} s ago` : `${Math.floor(seconds / 60)} min ago`;

function status(text) { ui.statusText.textContent = text; ui.status.hidden = !text; }
function render() {
  const connected = Boolean(socket);
  document.body.dataset.link = !connected ? "offline" : !ready ? "connecting" : cameraLate ? "late" : "live";
  ui.linkText.textContent = !connected ? "Offline" : !ready ? "Connecting" : cameraLate ? "Late" : "Live";
  ui.setup.hidden = connected;
  ui.session.hidden = !connected;

  const phase = !connected ? "off" : !ready ? "connecting" : !talking ? "ready" : voice;
  document.body.dataset.voice = phase;
  const name = companion || "your companion";
  const [title, detail] = {
    off: ["", ""],
    connecting: ["Connecting…", "Linking the Pocket to your server."],
    ready: ["Ready when you are", `Start a conversation, then call it by name.${maxMinutes ? ` Up to ${maxMinutes} min of voice.` : ""}`],
    preparing: ["Opening the microphone…", "Your server is getting its name recognizer ready."],
    listening: [`Say “${name}”`, "Listening for its name. Until then, audio stays on your server."],
    talking: [`Talking with ${name}`, "Speak naturally. Say goodbye when you are done."],
    ending: ["Ending the conversation…", "The camera and any recording keep going."],
  }[phase];
  ui.voiceTitle.textContent = title;
  ui.voiceDetail.textContent = camera?.recording && (phase === "listening" || phase === "talking")
    ? `During REC, start each request with “${name}”.` : detail;
  ui.connect.disabled = connected;
  // One button: start a conversation, or end it and keep filming.
  ui.start.textContent = talking ? "End conversation" : "Start conversation";
  ui.start.classList.toggle("secondary", talking);
  ui.start.disabled = !ready || !brains.length || voice === "ending";
  const brain = chosenBrain();
  ui.brain.disabled = talking || !brains.length;
  ui.brainDetail.textContent = brain ? brain.detail : "Offered by your server";
  if (brain && !brain.vision) ui.vision.checked = false;
  ui.vision.disabled = talking || !brain?.vision;
  ui.disconnect.disabled = !connected;
  ui.picture.disabled = !ready;
  ui.stopMove.disabled = !ready;
  arrows.forEach(button => { button.disabled = !ready; });

  const state = connected ? camera : null;
  const known = Boolean(state) && canRecord && typeof state.recording === "boolean";
  const recording = known && state.recording;
  const saving = known && Boolean(state.transitioning || state.storing);
  const elapsed = state?.elapsed_seconds || 0;
  ui.rec.hidden = !known;
  ui.rec.classList.toggle("on", recording && !saving);
  ui.rec.classList.toggle("busy", saving);
  ui.recText.textContent = saving ? "SAVING" : recording ? `REC  ${clock(elapsed)}` : "STANDBY";
  const battery = state?.battery_percent;
  ui.battery.hidden = !Number.isFinite(battery);
  ui.battery.classList.toggle("low", battery <= 15);
  ui.batteryText.textContent = `${battery}%`;
  ui.storage.hidden = !known || !Number.isFinite(state.remaining_seconds);
  if (!ui.storage.hidden) ui.storageText.textContent = duration(state.remaining_seconds);
  ui.record.disabled = !ready || !known || saving;
  ui.record.classList.toggle("on", recording);
  ui.record.setAttribute("aria-label", recording ? "Stop recording" : "Start recording");
  ui.recordLabel.textContent = ready && !canRecord ? "microSD recording\nunavailable" : !known ? "Waiting for\nthe camera" :
    saving ? "Saving…" : recording ? `Stop · ${clock(elapsed)}` : "Record";

  const picture = connected && ui.preview.hasAttribute("src");
  ui.viewfinder.classList.toggle("has-picture", picture);
  ui.placeholderText.textContent = !connected ? "Connect the Pocket to see its view" : !ready ? "Waiting for the Pocket…" : "Tap Refresh view to see the Pocket";
  ui.freshness.hidden = !picture;
  ui.freshnessText.textContent = `Still · ${ago(Math.floor((performance.now() - pictureAt) / 1000))}`;
}
function chosenBrain() { return brains.find(brain => brain.id === ui.brain.value); }
function offerBrains(offered) {
  if (!Array.isArray(offered) || !offered.length) throw new Error("The server offers no voice brain");
  brains = offered;
  ui.brain.replaceChildren(...brains.map(brain => new Option(brain.label, brain.id)));
  const saved = localStorage.getItem("companion-brain");
  ui.brain.value = brains.some(brain => brain.id === saved) ? saved : brains[0].id;
}
async function stopAudio() {
  if (worklet) { worklet.port.postMessage({type: "clear", epoch: 0}); worklet.disconnect(); }
  if (source) source.disconnect();
  if (microphone) microphone.getTracks().forEach(track => track.stop());
  const closing = context;
  worklet = source = microphone = context = null;
  if (closing) await closing.close();
}
function placeGuides() {
  // Thirds follow the picture itself, so a portrait or letterboxed frame keeps true thirds.
  const width = ui.preview.naturalWidth, height = ui.preview.naturalHeight;
  if (!width || !height) return;
  const frameWidth = ui.viewfinder.clientWidth, frameHeight = ui.viewfinder.clientHeight;
  const scale = Math.min(frameWidth / width, frameHeight / height);
  Object.assign(ui.thirds.style, {
    width: `${width * scale}px`, height: `${height * scale}px`,
    left: `${(frameWidth - width * scale) / 2}px`, top: `${(frameHeight - height * scale) / 2}px`, right: "auto", bottom: "auto",
  });
}
function send(message) {
  if (!socket || socket.readyState !== WebSocket.OPEN) throw new Error("The companion is disconnected");
  if (message instanceof ArrayBuffer) {
    // Only microphone audio is limited: a stop, a camera command or a playback report must pass a slow link.
    if (socket.bufferedAmount > 128000) throw new Error("The connection cannot keep up with microphone audio");
    socket.send(message);
  } else socket.send(JSON.stringify(message));
}
/** Ends the voice and keeps the camera: End conversation, or this browser's audio failed. */
async function endVoice(reason) {
  if (!talking || voice === "ending") return;
  voiceAttempt++;
  if (reason) status(`Voice stopped: ${reason}`);
  if (startSent) {
    // The server answers with voice_ended, also while it is still preparing this voice.
    voice = "ending"; render();
    // The server reports this reason back with voice_ended.
    send({type: "voice_stop", reason: reason || "you ended the conversation"});
  } else {
    // The server never heard of this voice.
    talking = false; voice = "off"; render();
  }
  await stopAudio();
}
async function cleanup(message) {
  if (shuttingDown) return;
  shuttingDown = true;
  voiceAttempt++;
  ready = talking = cameraLate = startSent = false;
  voice = "off"; camera = null;
  ui.preview.removeAttribute("src");
  await stopAudio();
  if (socket) { socket.onclose = null; socket.close(); socket = null; }
  for (const {reject, timer} of pending.values()) { clearTimeout(timer); reject(new Error("Disconnected")); }
  pending.clear();
  render(); status(message);
  shuttingDown = false;
}
function fail(error) { void cleanup(error.message || String(error)); }
async function control(command, arguments_ = {}) {
  const id = String(++sequence);
  const response = new Promise((resolve, reject) => {
    const timer = setTimeout(() => { pending.delete(id); reject(new Error("Camera did not confirm the command")); }, 12000);
    pending.set(id, {resolve, reject, timer});
  });
  try { send({type: "control", id, command, arguments: arguments_}); }
  catch (error) { const item = pending.get(id); clearTimeout(item.timer); pending.delete(id); throw error; }
  return response;
}
function cameraStatus(state) { camera = {...camera, ...state}; render(); }
async function message(event) {
  if (event.data instanceof ArrayBuffer) {
    if (event.data.byteLength < 7 || new Uint8Array(event.data)[0] !== 2) throw new Error("Invalid speaker packet");
    // Speech still in flight when a voice ends is dropped.
    if (worklet) worklet.port.postMessage({type: "audio", data: event.data}, [event.data]);
    else if (!voiceUsed) throw new Error("Unexpected speaker audio");
    return;
  }
  const data = JSON.parse(event.data);
  if (data.type === "protocol") { requireProtocol(data.version); protocolConfirmed = true; return; }
  if (!protocolConfirmed && data.type !== "error") throw new Error("Server did not confirm its protocol. Update the server and reload this page.");
  if (data.type === "ready") {
    requireProtocol(data.version);
    offerBrains(data.brains);
    ready = true; canRecord = data.can_record; maxMinutes = data.max_minutes;
    status("Camera connected. Start a conversation when you are ready.");
    render();
  } else if (data.type === "audio_config") {
    if (!talking || !startSent || worklet) throw new Error("Unexpected voice configuration");
    // End conversation was pressed while the server prepared: its voice_stop ends this voice.
    if (voice === "ending") return;
    try {
      worklet = new AudioWorkletNode(context, "companion-audio", {
        processorOptions: {inputRate: data.input_rate, outputRate: data.output_rate},
        numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1],
      });
      worklet.port.onmessage = event => {
        try {
          if (event.data instanceof ArrayBuffer) send(event.data);
          else if (event.data.type === "error") throw new Error(event.data.message);
          else send(event.data);
        } catch (error) { endVoice(error.message).catch(fail); }
      };
      source = context.createMediaStreamSource(microphone);
      source.connect(worklet); worklet.connect(context.destination);
    } catch (error) { await endVoice(error.message); return; }
    send({type: "audio_ready"});
  } else if (data.type === "vision") {
    // The model changed image sharing on a spoken request.
    if (!["off", "on-demand"].includes(data.vision)) throw new Error("Unknown vision setting");
    ui.vision.checked = data.vision === "on-demand";
    status(`Pocket view sharing is now ${data.vision === "off" ? "off" : "on"}.`);
    render();
  } else if (data.type === "listening") { voice = "listening"; companion = data.name; status(""); render(); }
  else if (data.type === "talking") { voice = "talking"; companion = data.name; status(""); render(); }
  else if (data.type === "conversation_ended") { voice = "listening"; status("Conversation finished. Waiting for the name again."); render(); }
  else if (data.type === "voice_ended") {
    // Only the voice ended: the camera, its picture and any recording carry on.
    await stopAudio();
    talking = startSent = false; voice = "off";
    status(`Voice ended: ${data.reason}. The camera stays connected.`);
    render();
  }
  else if (data.type === "camera_status") { cameraLate = false; cameraStatus(data.state); }
  else if (data.type === "camera_late") { cameraLate = true; render(); }
  else if (data.type === "clear") worklet?.port.postMessage(data);
  else if (data.type === "control_result") {
    const item = pending.get(data.id);
    if (item) { clearTimeout(item.timer); pending.delete(data.id); data.ok ? item.resolve(data.result) : item.reject(new Error(data.error)); }
  } else if (data.type === "error") throw new Error(data.message);
  else throw new Error("Unknown companion message");
}
ui.connect.onclick = () => {
  const token = ui.token.value.trim();
  if (token.length < 32) { status("Enter the private pairing token from your server."); return; }
  socket = new WebSocket(`${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}/session`);
  socket.binaryType = "arraybuffer";
  protocolConfirmed = false;
  socket.onopen = () => { send({type: "auth", version: PROTOCOL_VERSION, role: "browser", token}); status("Connecting to the Pocket…"); };
  socket.onmessage = event => { message(event).catch(fail); };
  socket.onerror = () => fail(new Error("Connection failed. Check the server address and trusted HTTPS certificate."));
  socket.onclose = event => { void cleanup(`Disconnected${event.reason ? `: ${event.reason}` : ""}. Check the camera if recording was in progress.`); };
  render(); status("Connecting…");
};
ui.start.onclick = async () => {
  try {
    if (talking) { await endVoice(""); return; }
    const brain = chosenBrain();
    const attempt = ++voiceAttempt;
    talking = voiceUsed = true; startSent = false; voice = "preparing"; render();
    let audio, stream;
    try {
      audio = new AudioContext({latencyHint: "interactive"});
      await audio.resume();
      await audio.audioWorklet.addModule("/audio-worklet.js");
      if (attempt === voiceAttempt) {
        stream = await navigator.mediaDevices.getUserMedia({audio: {channelCount: 1, echoCancellation: true, noiseSuppression: true}, video: false});
      }
    } catch (error) {
      stream?.getTracks().forEach(track => track.stop());
      if (audio) await audio.close();
      // The microphone failed before the server heard of this voice: the camera stays connected.
      if (attempt === voiceAttempt) { talking = false; voice = "off"; render(); status(`Could not open the microphone: ${error.message}`); }
      return;
    }
    if (attempt !== voiceAttempt) {
      // End or Disconnect canceled this attempt, including any outstanding microphone permission.
      stream?.getTracks().forEach(track => track.stop());
      await audio.close();
      return;
    }
    context = audio; microphone = stream;
    // The browser test page follows the speaker's language and has no custom instructions.
    send({
      type: "start",
      vision: ui.vision.checked && brain.vision ? "on-demand" : "off",
      brain: brain.id,
      ai_language: "auto",
      custom_instructions: "",
    });
    startSent = true;
    status("");
  } catch (error) { fail(error); }
};
// A refused or failed camera command is news for the person, not a reason to drop the camera.
function commandFailed(error) { status(`Camera command failed: ${error.message}`); }
ui.brain.onchange = () => { localStorage.setItem("companion-brain", ui.brain.value); render(); };
ui.disconnect.onclick = () => { try { send({type: "stop"}); } finally { void cleanup("Disconnected"); } };
arrows.forEach(button => { button.onclick = () => { control("move", {direction: button.dataset.direction, seconds: 0.35, speed: 0.12}).catch(commandFailed); }; });
ui.stopMove.onclick = () => { control("stop").catch(commandFailed); };
ui.record.onclick = () => { control(camera?.recording ? "stop_recording" : "start_recording").then(cameraStatus).catch(commandFailed); };
ui.picture.onclick = () => {
  control("picture").then(result => {
    pictureAt = performance.now();
    ui.preview.src = `data:image/jpeg;base64,${result.jpeg}`;
    render();
  }).catch(commandFailed);
};
ui.preview.onload = placeGuides;
window.addEventListener("resize", placeGuides);
window.addEventListener("pagehide", () => { if (socket) socket.close(); });
render();
