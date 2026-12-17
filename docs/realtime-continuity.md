# Long voice conversations

Pocket/Jibwing and C210/MyCamIsAlive use the same `RealtimeSession`. A provider's
connection or session limit does not create a new local camera conversation.

| Provider | Continuation |
| --- | --- |
| Gemini Live 1, Gemini 4 Live and earlier turn-based models | Reuse the provider's session-resumption handle on `goAway` with context compression enabled. |
| Gemini Live Duplex 1 | On `interaction.requires_reconnection`, close the old socket and send `interaction.connect` with the same interaction ID. |
| ElevenLabs Agents | Starts a fresh provider session before the configured 7,200-second ceiling. |
| GPT-Live, WebSocket or WebRTC | Reads `session.expires_at` from the server and starts a fresh session before that deadline. Both the live voice and its Responses backend receive recent text. |

Duplex creates interactions with `store: false`. It pauses sends during an announced
connection change and retains pending tool calls and caption segments. A final
stop sends `interaction.complete` and waits for `interaction.completed`. The bridge
counts changes in cumulative usage and retains the latest reported counters even
if the connection fails. A controlled provider test confirmed reattachment to the
same ID and completion. Local tests simulated the maintenance notice and a stop
during reconnection. An unannounced disconnection still ends voice with an error.

For ElevenLabs and GPT-Live, fresh-session renewal looks for a quiet boundary in the last two minutes:
no speech playing, unfinished transcript, tool action, image response, target
selection, or pending PIN/voice confirmation. Microphone capture continues during
the handoff; buffered audio is sent at a controlled rate afterward. A brief reply
delay is possible. This is planned renewal, not an automatic retry after arbitrary
network, authentication, moderation, or provider errors. If renewal fails, or no
safe boundary exists before expiry, the conversation reports a clear error.

The local conversation keeps its identity, transcript, tool runner, camera
connection, recording, accepted tracking target, scene map, phone view and zoom,
audio routes, image-sharing permission, and authorization state. No arrival
gesture or wake-name gate runs again. Permission deadlines continue to expire on
the original clock. Pending confirmations finish or expire before fresh-session renewal.

The new provider receives current state and bounded recent text. Older text
remains in the local conversation and can be searched or paged with the read-only
`conversation_history` tool. The same PIN/forgotten-line filtering used by the
local conversation applies. This is text continuity, not an identical copy of the
provider's hidden state: old image attachments are not reuploaded, and the AI can
request a fresh image through the existing permission checks. Completed actions
are not replayed; after a fresh session, camera tools wait for new microphone
speech. Native session resumption also deduplicates repeated tool-call IDs.

During Pocket recording, each admitted request has its own provider connection.
The bridge keeps camera state and any still-valid confirmation locally between
requests. A confirmation needs a fresh named phrase. Alongside recent conversation
text, the bridge sends only the request ID and description as pending confirmation
state. Local listening between requests uses no connected minutes. Confirmation
deadlines keep running.

Your configured conversation duration, idle timeout, and daily minute budget
still apply to the entire conversation. Provider renewal does not restart these
limits, count another local conversation, or reset usage totals. Jibwing accepts
any finite positive `--max-minutes` value; raise the daily budget separately if you
want to use longer conversations. Nothing silently raises spending limits.

Provider references: [Gemini session management](https://aistudio.google.com/docs/live-api/session-management),
[Gemini Live Interactions](https://aistudio.google.com/docs/live-api/live-interactions),
[Gemini Live Duplex 1](https://aistudio.google.com/docs/live-api/duplex),
[ElevenLabs agent configuration](https://elevenlabs.io/docs/eleven-agents/customization/agent-behavior),
[GPT-Live session metadata](https://developers.openai.com/api/reference/resources/live/primary-websocket),
and [GPT-Live history](https://developers.openai.com/api/docs/guides/live-conversations).
