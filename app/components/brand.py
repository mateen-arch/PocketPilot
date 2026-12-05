"""Risk-aware browser tab branding, with a neutral static-icon fallback."""
import html
import streamlit.components.v1 as components

_STATES = {
    "neutral": ("#147d78", "PocketPilot"),
    "safe": ("#16734c", "(OK) PocketPilot"),
    "watch": ("#99620a", "(Watch) PocketPilot"),
    "risk": ("#b53f48", "(Risk) PocketPilot"),
}


def favicon_state(state: str) -> tuple[str, str]:
    """Return the local favicon color and tab title for a known risk state."""
    return _STATES.get(state, _STATES["neutral"])


def set_favicon_state(state: str = "neutral") -> None:
    """Best-effort parent-tab update; blocked iframe access leaves the static icon."""
    color, title = favicon_state(state)
    markup = f"""<script>
    try {{
      const doc = window.parent.document;
      let icon = doc.querySelector('link[rel~="icon"]');
      if (!icon) {{ icon = doc.createElement('link'); icon.rel = 'icon'; doc.head.appendChild(icon); }}
      const svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect x="2" y="2" width="28" height="28" rx="8" fill="{color}"/><path d="M9 21 23 9l-4 14-4-6-6 4z" fill="white"/></svg>';
      icon.href = 'data:image/svg+xml,' + encodeURIComponent(svg);
      doc.title = {html.escape(title)!r};
      document.body.dataset.parentBranding = 'updated';
    }} catch (error) {{ document.body.dataset.parentBranding = 'blocked'; }}
    </script>"""
    components.html(markup, height=0, scrolling=False)
