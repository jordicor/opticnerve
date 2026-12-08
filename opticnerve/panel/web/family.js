// Family: the people the pet knows (with their consent), their switches, what it knows about them, adding someone.

import { avatarClass, call, clear, confirmSheet, face, h, icon, segmented, session, sheet, showError, switchRow, t, toast } from "./ui.js";

const SWITCHES = ["recognize", "remember", "follow"];
const ENROLL_POLL_SECONDS = 0.7;

export function render() {
  const owner = session.me.viewer.role === "owner";
  let cameras = [];
  const list = h("div");
  const el = h(
    "div",
    { class: "view" },
    h("div", { class: "view__head" }, h("h1", { class: "view__title", text: t("family.title") })),
    h("p", { class: "view__lead", text: t("family.lead") }),
    list,
  );

  function personCard(person) {
    const tags = [h("span", { class: `tag${person.role === "owner" ? " tag--owner" : ""}`, text: t(`family.${person.role}`) })];
    if (person.me) tags.push(h("span", { class: "tag", text: t("family.you") }));
    const switches = SWITCHES.map((key) =>
      switchRow({
        label: t(`family.switch.${key}`),
        hint: t(`family.switch.${key}.hint`),
        checked: person.switches[key],
        onchange: async (value, input) => {
          input.disabled = true;
          try {
            // Only this switch: a screen opened earlier must not send back another switch's old value.
            Object.assign(person, await call("set_switches", { person_id: person.id, switches: { [key]: value } }));
          } catch (error) {
            input.checked = !value;
            showError(error);
          } finally {
            input.disabled = false;
          }
        },
      }),
    );
    const actions = [
      h("button", {
        type: "button",
        class: "button button--quiet",
        text: person.me ? t("family.knowsMe") : t("family.knows", { who: person.name }),
        onclick: () => openFacts(person),
      }),
    ];
    if (owner && person.me && !person.face) {
      actions.push(h("button", { type: "button", class: "button", text: t("family.addMyFace"), onclick: () => addSomeone(person) }));
    }
    if (owner && !person.me && person.role !== "owner") {
      actions.push(h("button", { type: "button", class: "button button--danger", text: t("family.delete"), onclick: () => remove(person) }));
    }
    return h(
      "article",
      { class: "card" },
      h(
        "div",
        { class: "person__head" },
        h("div", { class: avatarClass(person.name), text: person.name.slice(0, 1).toUpperCase() }),
        h("div", {}, h("div", { class: "person__name", text: person.name }), h("div", {}, tags)),
      ),
      h("div", { class: "list" }, switches),
      h("div", { class: "person__actions" }, actions),
    );
  }

  function openFacts(person) {
    const body = h("div", {}, h("p", { class: "muted", text: "…" }));
    sheet(() => [h("h2", { class: "sheet__title", text: person.me ? t("family.knowsMe") : t("family.knows", { who: person.name }) }), body]);
    call("facts", { person_id: person.id })
      .then((facts) => {
        clear(body);
        if (!facts.length) body.append(h("p", { class: "empty", text: t("family.knowsNothing") }));
        for (const fact of facts) {
          const row = h(
            "div",
            { class: "fact" },
            h("div", { class: "fact__text" }, h("div", { text: fact.text }), fact.when ? h("div", { class: "fact__when", text: fact.when.slice(0, 10) }) : null),
          );
          const forget = h("button", { type: "button", class: "chip" }, icon("trash", "icon--s"), t("family.forget"));
          forget.addEventListener("click", async () => {
            forget.disabled = true;
            try {
              await call("forget_fact", { person_id: person.id, fact_id: fact.id });
              row.remove();
              toast(t("family.forgotten"));
              if (!body.querySelector(".fact")) body.append(h("p", { class: "empty", text: t("family.knowsNothing") }));
            } catch (error) {
              forget.disabled = false;
              showError(error);
            }
          });
          row.append(forget);
          body.append(row);
        }
      })
      .catch(showError);
  }

  async function remove(person) {
    const sure = await confirmSheet({ title: t("family.delete"), lead: t("family.deleteConfirm", { name: person.name }), confirm: t("family.delete"), danger: true });
    if (!sure) return;
    try {
      await call("delete_person", { person_id: person.id });
      toast(t("family.deleted", { name: person.name }));
      load();
    } catch (error) {
      showError(error);
    }
  }

  // ---------- Adding someone, with their consent ----------

  // With a person (the owner paired without a face), it adds that person's face instead of someone new.
  function addSomeone(person = null) {
    let name = person?.name ?? "";
    const role = person?.role ?? "member";
    let camera = cameras[0]?.name ?? null;
    let poll = 0;
    let closed = false;
    sheet(
      (close) => {
        const body = h("div");
        const step = (...children) => {
          clear(body);
          // A step leaves out what does not apply (null), as h() does.
          body.append(...children.flat().filter((child) => child !== null && child !== undefined && child !== false));
          body.querySelector("input")?.focus({ preventScroll: true });
        };

        const askName = () => {
          const input = h("input", { type: "text", class: "input", value: name, maxlength: 40, autocomplete: "off" });
          const next = h("button", { type: "button", class: "button", text: t("common.next"), disabled: !name.trim() });
          input.addEventListener("input", () => {
            name = input.value;
            next.disabled = !name.trim();
          });
          next.addEventListener("click", () => askConsent());
          input.addEventListener("keydown", (event) => {
            if (event.key === "Enter" && name.trim()) askConsent();
          });
          step(
            h("h2", { class: "sheet__title", text: t("family.add") }),
            h("label", { class: "field" }, h("span", { class: "field__label", text: t("family.add.name") }), input),
            h("div", { class: "sheet__actions" }, h("button", { type: "button", class: "button button--quiet", text: t("common.cancel"), onclick: close }), next),
          );
        };

        const askConsent = () => {
          name = name.trim();
          const agree = h("input", { type: "checkbox" });
          const next = h("button", { type: "button", class: "button", text: t("common.next"), disabled: true });
          agree.addEventListener("change", () => (next.disabled = !agree.checked));
          next.addEventListener("click", () => askCamera());
          step(
            h("h2", { class: "sheet__title", text: t("family.add.consentTitle") }),
            h(
              "ul",
              { class: "consent" },
              ["family.add.consent1", "family.add.consent2", "family.add.consent3"].map((key) => h("li", {}, icon("check"), h("span", { text: t(key) }))),
            ),
            h("label", { class: "agree" }, agree, h("span", { text: t("family.add.agree", { name }) })),
            h("div", { class: "sheet__actions" }, h("button", { type: "button", class: "button button--quiet", text: person ? t("common.cancel") : t("common.back"), onclick: person ? close : askName }), next),
          );
        };

        const askCamera = (reason = null) => {
          const start = h("button", { type: "button", class: "button", text: reason ? t("family.add.retry") : t("family.add.start") }, icon("camera"));
          start.addEventListener("click", () => enroll());
          step(
            h("h2", { class: "sheet__title", text: reason ? t(`family.add.fail.${reason}`) : t("family.add") }),
            cameras.length > 1
              ? [
                  h("p", { class: "field__label", text: t("family.add.camera") }),
                  segmented(
                    cameras.map((item) => [item.name, item.room || item.name]),
                    camera,
                    (value) => (camera = value),
                  ),
                ]
              : null,
            h("p", { class: "sheet__lead", text: t("family.add.look", { name }) }),
            h("div", { class: "sheet__actions" }, h("button", { type: "button", class: "button button--quiet", text: t("common.cancel"), onclick: close }), start),
          );
        };

        const enroll = async () => {
          const ring = h("div", { class: "ring" }, h("div", {}, face("companion")));
          const label = h("p", { class: "sheet__lead", text: t("family.add.looking") });
          step(h("h2", { class: "sheet__title", text: t("family.add.look", { name }) }), ring, label);
          let job;
          try {
            job = (await call("start_enrollment", { name, role, camera })).job;
          } catch (error) {
            if (closed) return;
            showError(error);
            askCamera();
            return;
          }
          if (closed) return;
          const tick = async () => {
            try {
              const status = await call("enrollment", { job });
              if (closed) return;
              ring.style.setProperty("--p", String(status.progress ?? 0));
              if (status.state === "done") {
                step(
                  h("div", { class: "done" }, face("companion", true), h("h2", { class: "sheet__title", text: t("family.add.done", { name }) })),
                  h("div", { class: "sheet__actions" }, h("button", { type: "button", class: "button", text: t("common.ok"), onclick: close })),
                );
                load();
                return;
              }
              if (status.state === "failed") {
                askCamera(status.reason || "timeout");
                return;
              }
              poll = setTimeout(tick, ENROLL_POLL_SECONDS * 1000);
            } catch (error) {
              if (closed) return;
              showError(error);
              askCamera();
            }
          };
          tick();
        };

        if (person) askConsent();
        else askName();
        return body;
      },
      {
        onClose: () => {
          closed = true;
          clearTimeout(poll);
        },
      },
    );
  }

  async function load() {
    try {
      const [people, state] = await Promise.all([call("people"), call("state")]);
      cameras = state.cameras;
      clear(list);
      const sorted = [...people].sort((a, b) => Number(b.me) - Number(a.me) || Number(b.role === "owner") - Number(a.role === "owner") || a.name.localeCompare(b.name));
      list.append(...sorted.map(personCard));
      if (owner) list.append(h("button", { type: "button", class: "add-card", onclick: () => addSomeone() }, icon("plus"), t("family.add")));
    } catch (error) {
      showError(error);
    }
  }

  load();
  return { el, stop() {} };
}
