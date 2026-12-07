"""Offline process-isolation checks; no model weights or internet required."""
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import cloud_runtime as runtime


class CloudRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        worker = root / 'cloud_runtime.py'
        shutil.copy2(runtime.__file__, worker)
        (root / 'src').mkdir()
        (root / 'src/__init__.py').touch()
        # The fixture runs in the actual subprocess, not a mocked Popen.
        (root / 'src/assistant.py').write_text('''
import os, time, signal

def ask(question, approach):
    if question == 'fail':
        raise ValueError('fixture failure')
    if question == 'killed':
        os.kill(os.getpid(), signal.SIGKILL)
    if question == 'slow':
        time.sleep(10)
    return {'answer': question, 'selected': approach, 'pid': os.getpid(),
            'diagnostics': [{'stage': 'final'}], 'cited_pages': [15]}
''')
        paths = patch.multiple(runtime, PROJECT_ROOT=root, _WORKER=worker)
        paths.start()
        self.addCleanup(paths.stop)
        env = patch.dict(os.environ, {'RAG_CLOUD_TIMEOUT': '10'})
        env.start()
        self.addCleanup(env.stop)

    def test_each_question_gets_fresh_worker(self):
        a = runtime.isolated_ask('first', 'M1')
        b = runtime.isolated_ask('second', 'M3')
        self.assertNotEqual(a['pid'], b['pid'])
        self.assertNotEqual(a['pid'], os.getpid())
        self.assertEqual(b['selected'], 'M3')
        self.assertEqual(b['cited_pages'], [15])
        self.assertEqual(b['diagnostics'], [{'stage': 'final'}])
        # communicate() waits for process exit before returning the answer.
        with self.assertRaises(ProcessLookupError):
            os.kill(b['pid'], 0)

    def test_errors_release_lock(self):
        with self.assertRaisesRegex(RuntimeError, 'ValueError: fixture failure'):
            runtime.isolated_ask('fail')
        self.assertEqual(runtime.isolated_ask('retry')['answer'], 'retry')

    def test_killed_worker_does_not_block_next_query(self):
        with self.assertRaisesRegex(RuntimeError, 'worker was killed'):
            runtime.isolated_ask('killed')
        self.assertEqual(runtime.isolated_ask('retry')['answer'], 'retry')

    def test_timeout_releases_lock(self):
        with patch.dict(os.environ, {'RAG_CLOUD_TIMEOUT': '1'}):
            with self.assertRaisesRegex(RuntimeError, 'exceeded 1 seconds'):
                runtime.isolated_ask('slow')
        self.assertEqual(runtime.isolated_ask('retry')['answer'], 'retry')

    def test_concurrent_request_rejected(self):
        with runtime._QUERY_LOCK:
            with self.assertRaisesRegex(RuntimeError, 'Another question'):
                runtime.isolated_ask('busy')

    def test_cloud_detection_and_override(self):
        with patch.dict(os.environ, {'RAG_CLOUD_MODE': 'auto'}):
            self.assertFalse(runtime.cloud_enabled())
            with patch.object(runtime, 'PROJECT_ROOT', Path('/mount/src/chambal_multimodal_rag')):
                self.assertTrue(runtime.cloud_enabled())
        with patch.dict(os.environ, {'RAG_CLOUD_MODE': '1'}):
            self.assertTrue(runtime.cloud_enabled())
        with patch.dict(os.environ, {'RAG_CLOUD_MODE': '0'}):
            self.assertFalse(runtime.cloud_enabled())


if __name__ == '__main__':
    unittest.main()
