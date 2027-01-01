// The language of the page: ?lang= in the address, else the last choice, else the language of the browser.  zh, en, ja.
// The choice is kept in localStorage under "lang", so that every page of the site follows it.  The same file in all projects.
const LANGS = { zh: ["中", "中文"], en: ["EN", "English"], ja: ["日", "日本語"] };
const LANG = (() => {
  const asked = new URLSearchParams(location.search).get("lang"); let last;
  try { if (asked in LANGS) localStorage.setItem("lang", asked); last = localStorage.getItem("lang"); } catch {}
  return [asked, last, (navigator.language || "").slice(0, 2)].find(x => x in LANGS) ?? "en";
})();
document.documentElement.lang = LANG;
function setLang(to) {
  try { localStorage.setItem("lang", to); } catch {}
  const u = new URL(location.href); u.searchParams.delete("lang"); if (location.protocol === "file:") u.searchParams.set("lang", to);
  history.replaceState(null, "", u); location.reload();
}
addEventListener("DOMContentLoaded", () => document.querySelectorAll(".langs").forEach(e => {
  e.innerHTML = Object.entries(LANGS).map(([k, [s, name]]) => `<button type="button" lang="${k}" title="${name}" aria-label="${name}" aria-pressed="${k === LANG}">${s}</button>`).join("");
  e.querySelectorAll("button").forEach(b => { b.onclick = () => b.lang === LANG ? e.classList.toggle("open") : setLang(b.lang); });      // on a phone only the present one is seen until it is touched
}));
