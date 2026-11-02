from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from neuro_trainer.dataset import (
    DEFAULT_SYSTEM, Segment, TranscriptStore, anonymize, export_dataset, make_examples, split_by_stream,
)
from neuro_trainer.recordings import RecordingLibrary
from neuro_trainer.workspace import Workspace


def segment(recording: str, index: int, speaker: str, text: str, *, verified: bool = True, excluded: bool = False) -> Segment:
    return Segment(f"{recording}:{index}", recording, index, index * 2.0, index * 2.0 + 1.0,
                   text, speaker=speaker, verified=verified, excluded=excluded)


class DatasetTests(unittest.TestCase):
    def test_only_verified_target_response_and_anonymized_context(self) -> None:
        segments = [
            segment("a", 0, "viewer", "some_user: hello @fan_22"),
            segment("a", 1, "neuro", "Hello!"),
            segment("a", 2, "neuro", "Not verified", verified=False),
            segment("a", 3, "evil", "Keep me separate"),
        ]
        examples, _skipped, _duplicates = make_examples(segments)
        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0].messages[2]["content"], "Hello!")
        self.assertIn("USER: hello @USER", examples[0].messages[1]["content"])
        evil, _, _ = make_examples(segments, target="evil")
        self.assertEqual(evil[0].messages[2]["content"], "Keep me separate")

    def test_duplicates_are_removed(self) -> None:
        segments = [segment("a", 0, "viewer", "Hi"), segment("a", 1, "neuro", "Same"),
                    segment("a", 2, "neuro", "Same")]
        _examples, _skipped, duplicates = make_examples(segments, context_turns=0)
        self.assertEqual(duplicates, 1)

    def test_stream_split_never_splits_one_recording(self) -> None:
        examples = []
        for recording in ("a", "b", "c"):
            examples.extend(make_examples([segment(recording, 0, "viewer", "Question"),
                                           segment(recording, 1, "neuro", f"Answer {recording}")])[0])
        train, evaluation, eval_ids = split_by_stream(examples, 0.34)
        self.assertEqual(len(eval_ids), 1)
        self.assertTrue(all(example.recording_id not in eval_ids for example in train))
        self.assertTrue(all(example.recording_id in eval_ids for example in evaluation))

    def test_export_and_general_examples_have_manifest_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            workspace = Workspace(base / "workspace").ensure()
            examples = []
            for recording in ("a", "b"):
                examples.extend(make_examples([segment(recording, 0, "viewer", "Question"),
                                               segment(recording, 1, "neuro", "Answer")])[0])
            general = base / "general.jsonl"
            general.write_text(json.dumps({"messages": [{"role": "user", "content": "2+2?"},
                                                        {"role": "assistant", "content": "4"}]}) + "\n", encoding="utf-8")
            result = export_dataset(workspace, examples, name="test", eval_ratio=0.5,
                                    general_path=general, general_ratio=0.2)
            manifest = json.loads((result.output_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["split"], "entire_recordings")
            self.assertEqual(manifest["general_examples"], 1)
            self.assertEqual(result.train_count, 2)
            self.assertEqual(result.eval_count, 1)
            self.assertTrue(manifest["train_sha256"])

    def test_transcript_review_preserves_raw_and_persists_corrections(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            library = RecordingLibrary(Workspace(base / "workspace"))
            source = base / "sample.wav"
            source.write_bytes(b"audio")
            record = library.add([source])[0]
            raw_relative = f"transcripts/{record.id}.json"
            library.update(record.id, transcript_path=raw_relative)
            raw_path = library.workspace.root / raw_relative
            raw = {"segments": [{"start": 0, "end": 1, "text": " Hello ", "speaker": "SPEAKER_00"}]}
            raw_path.write_text(json.dumps(raw), encoding="utf-8")
            store = TranscriptStore(library)
            loaded = store.load(record.id)
            self.assertEqual(loaded[0].auto_speaker, "SPEAKER_00")
            store.update(record.id, loaded[0].id, text="Corrected", speaker="neuro", verified=True)
            reloaded = store.load(record.id)
            self.assertEqual(reloaded[0].text, "Corrected")
            self.assertEqual(reloaded[0].speaker, "neuro")
            self.assertEqual(json.loads(raw_path.read_text(encoding="utf-8")), raw)

    def test_protocol_examples_are_included_in_train_with_manifest_count(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            workspace = Workspace(base / "workspace").ensure()
            examples = make_examples([segment("a", 0, "viewer", "Question"),
                                      segment("a", 1, "neuro", "Answer")])[0]
            protocol = Path(__file__).parent.parent / "examples" / "protocol_examples.jsonl"
            result = export_dataset(workspace, examples, name="protocol", protocol_path=protocol)
            manifest = json.loads((result.output_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["protocol_examples"], 2)
            self.assertEqual(result.train_count, 3)

    def test_anonymize_replaces_only_common_handle_forms(self) -> None:
        self.assertEqual(anonymize("viewer_1: hi @friend"), "USER: hi @USER")


if __name__ == "__main__":
    unittest.main()
