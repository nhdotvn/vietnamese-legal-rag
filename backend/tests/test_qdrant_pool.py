import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Barrier
from unittest.mock import Mock, patch

import httpx

from app import vector_store as store
from app.observability import deadline


class SearchClientTest(unittest.TestCase):
    def setUp(self):
        store.close_search_client()
        self.addCleanup(store.close_search_client)
        self.enterContext(patch.dict(os.environ, QDRANT_URL="http://127.0.0.1:6333"))
        self.factory = self.enterContext(patch.object(store, "QdrantClient"))
        self.client = self.factory.return_value
        self.info = self.client.get_collection.return_value
        self.info.config.params.sparse_vectors = {store.BM25_VECTOR_NAME: {}}

    def test_concurrent_first_use_and_per_request_deadlines(self):
        start = Barrier(2)

        def request(sparse):
            start.wait(timeout=5)
            client = store.search_client(sparse=sparse)
            hook, = self.factory.call_args.kwargs["event_hooks"]["request"]
            req = httpx.Request("POST", "http://localhost/")
            hook(req)
            return client, req.extensions["timeout"]

        with ThreadPoolExecutor(2) as workers:
            with deadline(2):
                dense = workers.submit(copy_context().run, request, False)
            sparse = workers.submit(request, True)
            client, short = dense.result()
            other, normal = sparse.result()
        self.assertIs(client, other)
        self.factory.assert_called_once()
        self.client.get_collection.assert_called_once_with(store.QDRANT_COLLECTION)
        self.client.close.assert_not_called()
        self.assertTrue(all(0 < value <= 2 for value in short.values()))
        self.assertEqual(set(normal.values()), {15})
        with deadline(0), self.assertRaises(TimeoutError):
            store.search_client()
        store.close_search_client()
        self.client.close.assert_called_once()

    def test_failed_initialization_does_not_poison_pool(self):
        broken = Mock()
        broken.get_collection.side_effect = RuntimeError("offline")
        self.factory.side_effect = [broken, self.client]
        with self.assertRaises(RuntimeError):
            store.search_client()
        broken.close.assert_called_once()
        self.assertIs(store.search_client(sparse=True), self.client)

    def test_missing_sparse_index_preserves_dense_search(self):
        self.info.config.params.sparse_vectors = None
        with self.assertRaisesRegex(RuntimeError, "index_bm25"):
            store.search_client(sparse=True)
        self.assertIs(store.search_client(), self.client)
