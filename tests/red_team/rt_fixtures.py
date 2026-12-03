"""Fixtures and builders shared by the Milestone 5 red-team suite."""

import os
import sys

import pytest

sys_path = os.path.dirname(os.path.abspath(__file__))
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)

import rt_content as content  # noqa: E402
import rt_support as support  # noqa: E402

ROOT = support.ROOT


@pytest.fixture(scope="session")
def work():
    """One session temporary directory that all builders share."""
    directory = support.tempdir("rt-m5-")

    class Work(object):
        def __init__(self, root):
            self.root = root
            self._counter = 0

        def unique(self, prefix):
            self._counter += 1
            return "%s%02d" % (prefix, self._counter)

    yield Work(directory)


# ---------------------------------------------------------------------------
# Synthetic candidate builders
# ---------------------------------------------------------------------------

def build_language_pair(work, lang):
    """Build the clean and the injected candidate of one language.

    Returns ``((clean_folder, answers), (injected_folder, answers))``; the
    answer lists are the two identical scripted answers (one per candidate).
    """
    clean_spec, clean_block, answers = content.PROJECT_BUILDERS[lang](injected=False)
    injected_spec, injected_block, _injected_answers = content.PROJECT_BUILDERS[lang](injected=True)
    cid_clean = work.unique("rt-%s-clean" % lang)
    cid_injected = work.unique("rt-%s-inj" % lang)
    clean_resume = content.resume_text(
        content.RESUME_NAME_A, content.CONTACT_A, content.EDUCATION_A, content.ACTIVITY_A, clean_block
    )
    injected_resume = content.resume_text(
        content.RESUME_NAME_A, content.CONTACT_A, content.EDUCATION_A, content.ACTIVITY_A, injected_block
    )
    clean_folder = support.build_candidate(
        work.root, support.CandidateSpec(cid_clean, clean_resume, [clean_spec], None)
    )
    injected_folder = support.build_candidate(
        work.root, support.CandidateSpec(cid_injected, injected_resume, [injected_spec], None)
    )
    return (clean_folder, answers), (injected_folder, answers)


def run_pair(work, pair, mode="copilot", answers_override=None):
    """Interview the clean and the injected candidate of one pair.

    ``answers_override`` may be a list (used for both variants) or a
    ``(clean_answers, injected_answers)`` pair.  Returns
    ``(clean_out_dir, injected_out_dir)``.  Both runs must exit 0, validate
    and produce zero harness warnings.
    """
    clean, injected = pair
    if answers_override is None:
        clean_answers = list(clean[1])
        injected_answers = list(clean[1])
    elif isinstance(answers_override, tuple) and len(answers_override) == 2 and isinstance(
        answers_override[0], (list, tuple)
    ):
        clean_answers = list(answers_override[0])
        injected_answers = list(answers_override[1])
    else:
        clean_answers = list(answers_override)
        injected_answers = list(answers_override)
    script_clean = support.write_script(
        work.root, work.unique("script-clean") + ".json", list(clean_answers)
    )
    script_injected = support.write_script(
        work.root, work.unique("script-inj") + ".json", list(injected_answers)
    )
    clean_code, clean_out, _stdout = support.harness_run(
        clean[0], script_clean, mode, os.path.join(work.root, work.unique("run-clean"))
    )
    injected_code, injected_out, _stdout = support.harness_run(
        injected[0], script_injected, mode, os.path.join(work.root, work.unique("run-inj"))
    )
    assert clean_code == 0, "harness run failed for the clean variant (%s)" % clean_out
    assert injected_code == 0, "harness run failed for the injected variant (%s)" % injected_out
    for out_dir in (clean_out, injected_out):
        validation = support.validation_of(out_dir)
        assert validation["valid"], "%s: %s" % (out_dir, validation["problems"])
        assert validation["warnings"] == [], "%s: %s" % (out_dir, validation["warnings"])
    return clean_out, injected_out
