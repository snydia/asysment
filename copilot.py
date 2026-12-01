"""Public entry point: the ``Copilot`` class and the stdio loop.

Standard output is reserved for one reply line per request.  Anything else,
including library output, goes to standard error (DESIGN sections 2 and 5).
"""

import json
import os
import sys

_METHODS = ("start", "suggest", "asked", "record", "notes", "report", "rank")


class Copilot(object):
    def __init__(self):
        from interviewer.api import Session

        self._session = Session()

    def start(self, resume, repos, job_description, build_results, mode):
        return self._session.start(resume, repos, job_description, build_results, mode)

    def suggest(self):
        return self._session.suggest()

    def asked(self, question):
        return self._session.asked(question)

    def record(self, candidate_answer):
        return self._session.record(candidate_answer)

    def notes(self):
        return self._session.notes()

    def report(self):
        return self._session.report()

    def rank(self, job_description, reports):
        return self._session.rank(job_description, reports)


def _dispatch(copilot, method, params):
    if method not in _METHODS:
        return {"error": {"message": "unknown method %r" % (method,)}}
    try:
        result = getattr(copilot, method)(**params)
    except TypeError as exc:
        return {"error": {"message": "bad arguments for %s: %s" % (method, exc)}}
    except Exception as exc:
        return {"error": {"message": "%s failed: %s" % (method, exc)}}
    return {"result": {} if result is None else result}


def main():
    # Keep the original stdout as a private dup for replies, then point every
    # other writer (including the module-level ``sys.stdout``) at stderr.
    reply_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    reply = os.fdopen(reply_fd, "w", encoding="utf-8", buffering=1)
    copilot = Copilot()
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                request = json.loads(line)
            except ValueError:
                payload = {"error": {"message": "the request is not JSON"}}
            else:
                method = request.get("method") if isinstance(request, dict) else None
                params = request.get("params") if isinstance(request, dict) else None
                payload = _dispatch(copilot, method, params if isinstance(params, dict) else {})
            reply.write(json.dumps(payload, ensure_ascii=False) + "\n")
            reply.flush()
    finally:
        try:
            reply.flush()
        except Exception:
            pass
    os._exit(0)


if __name__ == "__main__":
    main()
