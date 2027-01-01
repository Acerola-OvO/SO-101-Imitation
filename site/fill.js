// Puts the words into the page.  data-t: the text of that name in text/<language>.js, data-t-alt and the like: the same for an attribute, data-n: a number from numbers.js.
// {name} inside a text is a number from numbers.js too, so that every number is written once for all languages.
const filled = s => s.replace(/\{(\w+)\}/g, (m, k) => typeof N === "object" && k in N ? N[k] : m);
document.querySelectorAll("[data-t]").forEach(e => { e.innerHTML = filled(T[e.dataset.t]); });
document.querySelectorAll("[data-n]").forEach(e => { e.textContent = N[e.dataset.n]; });
document.querySelectorAll("[data-nav]").forEach(e => { e.dataset.nav = filled(T[e.dataset.nav]); });
for (const a of ["alt", "aria-label", "content"]) document.querySelectorAll(`[data-t-${a}]`).forEach(e => e.setAttribute(a, filled(T[e.getAttribute("data-t-" + a)])));
if (location.protocol === "file:") document.querySelectorAll("#top .up[href='/']").forEach(e => { e.hidden = true; });
// clips with words in the picture: name.mp4 is Chinese, name_en.mp4 and name_ja.mp4 the same clip in the other languages
document.querySelectorAll("video[data-said]").forEach(v => { const n = v.dataset.said + (LANG === "zh" ? "" : "_" + LANG); v.poster = n + ".jpg"; v.src = n + ".mp4"; });
