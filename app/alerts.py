from __future__ import annotations

import json
import logging
import threading
import urllib.request

log = logging.getLogger("ppe.alerts")


def send(event: dict, webhook_url: str | None = None):
    log.warning(
        "VIOLATION camera=%s person=#%s missing=%s",
        event["camera"], event["track_id"], event["item"],
    )
    if not webhook_url:
        return

    def _post():
        try:
            req = urllib.request.Request(
                webhook_url,
                data=json.dumps(event).encode(),
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(req, timeout=5).close()
        except Exception as exc:  # network errors must never stop the pipeline
            log.error("webhook failed: %s", exc)

    threading.Thread(target=_post, daemon=True).start()
