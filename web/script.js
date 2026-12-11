/* ==========================================================================
   WAMler — minimal interactions + language preference
   ========================================================================== */

(function () {
  "use strict";

  var pageLang = document.documentElement.lang === "ru" ? "ru" : "en";
  var strings =
    pageLang === "ru"
      ? { open: "Открыть меню", close: "Закрыть меню", copied: "Скопировано" }
      : { open: "Open menu", close: "Close menu", copied: "Copied" };

  /* ------------------------------------------------------------------------
     Language preference (cookie + localStorage fallback for file://)
     ------------------------------------------------------------------------ */

  function readLang() {
    var cookies = document.cookie ? document.cookie.split("; ") : [];
    for (var i = 0; i < cookies.length; i++) {
      var pair = cookies[i].split("=");
      if (pair[0] === "wamler_lang" && (pair[1] === "en" || pair[1] === "ru")) {
        return pair[1];
      }
    }
    try {
      var stored = localStorage.getItem("wamler_lang");
      return stored === "en" || stored === "ru" ? stored : null;
    } catch (error) {
      return null;
    }
  }

  function saveLang(lang) {
    var maxAge = 60 * 60 * 24 * 365;
    document.cookie =
      "wamler_lang=" + lang + "; path=/; max-age=" + maxAge + "; SameSite=Lax";
    try {
      localStorage.setItem("wamler_lang", lang);
    } catch (error) {
      /* Storage may be unavailable; the cookie is the primary preference. */
    }
  }

  if (!readLang()) saveLang(pageLang);

  document.querySelectorAll("[data-lang-link]").forEach(function (link) {
    link.addEventListener("click", function () {
      var lang = link.getAttribute("data-lang-link");
      if (lang === "en" || lang === "ru") saveLang(lang);
    });
  });

  /* ------------------------------------------------------------------------
     Header border on scroll
     ------------------------------------------------------------------------ */

  var header = document.getElementById("header");
  if (header) {
    var updateHeader = function () {
      header.classList.toggle("is-scrolled", window.scrollY > 8);
    };
    updateHeader();
    window.addEventListener("scroll", updateHeader, { passive: true });
  }

  /* ------------------------------------------------------------------------
     Mobile menu
     ------------------------------------------------------------------------ */

  var menuBtn = document.getElementById("menuBtn");
  var nav = document.getElementById("mainNav");

  if (menuBtn && nav) {
    var closeMenu = function () {
      nav.classList.remove("is-open");
      menuBtn.setAttribute("aria-expanded", "false");
      menuBtn.setAttribute("aria-label", strings.open);
    };

    menuBtn.addEventListener("click", function () {
      var open = !nav.classList.contains("is-open");
      nav.classList.toggle("is-open", open);
      menuBtn.setAttribute("aria-expanded", String(open));
      menuBtn.setAttribute("aria-label", open ? strings.close : strings.open);
    });

    nav.addEventListener("click", function (event) {
      if (event.target.closest("a")) closeMenu();
    });

    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape") closeMenu();
    });

    document.addEventListener("click", function (event) {
      if (!nav.contains(event.target) && !menuBtn.contains(event.target)) closeMenu();
    });
  }

  /* ------------------------------------------------------------------------
     Copy code commands
     ------------------------------------------------------------------------ */

  document.querySelectorAll(".copy-btn").forEach(function (button) {
    button.addEventListener("click", async function () {
      var text = button.dataset.copy || "";
      var ok = false;

      try {
        await navigator.clipboard.writeText(text);
        ok = true;
      } catch (error) {
        var area = document.createElement("textarea");
        area.value = text;
        area.setAttribute("readonly", "");
        area.style.position = "fixed";
        area.style.opacity = "0";
        document.body.appendChild(area);
        area.select();
        try {
          ok = document.execCommand("copy");
        } catch (copyError) {
          ok = false;
        }
        document.body.removeChild(area);
      }

      if (!ok) return;

      var label = button.textContent;
      button.textContent = strings.copied;
      button.classList.add("is-copied");
      setTimeout(function () {
        button.textContent = label;
        button.classList.remove("is-copied");
      }, 1600);
    });
  });

  /* ------------------------------------------------------------------------
     Footer year
     ------------------------------------------------------------------------ */

  var year = document.getElementById("year");
  if (year) year.textContent = String(new Date().getFullYear());
})();
