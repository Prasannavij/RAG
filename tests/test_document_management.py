import tempfile
import unittest
from pathlib import Path
from uuid import uuid4
from unittest.mock import patch

import chromadb
from document_identity import document_id_for, sha256_file
from ingestion.document_loader import load_pdf
from ingestion.text_splitter import create_chunks
from document_management import (
    DocumentNotFound,
    IndexDeletionFailed,
    delete_index,
    delete_permanently,
    delete_source,
    list_documents,
)


class FakeCollection:
    def __init__(self, records=None, fail_after_deleting=None):
        self.records = {
            record_id: metadata.copy()
            for record_id, metadata in (records or {}).items()
        }
        self.fail_after_deleting = fail_after_deleting

    def get(self, include=None, ids=None):
        selected_ids = list(self.records)
        if ids is not None:
            selected_ids = [record_id for record_id in ids if record_id in self.records]
        return {
            "ids": selected_ids,
            "metadatas": [self.records[record_id] for record_id in selected_ids],
        }

    def count(self):
        return len(self.records)

    def delete(self, ids=None, where=None):
        for record_id in list(ids or []):
            self.records.pop(record_id, None)
            if self.fail_after_deleting == 1:
                self.fail_after_deleting = None
                raise RuntimeError("simulated ChromaDB interruption")
            if self.fail_after_deleting is not None:
                self.fail_after_deleting -= 1


class DocumentManagementTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.documents_dir = Path(self.temp_dir.name)
        self.pdf_path = self.documents_dir / "alpha.pdf"
        self.pdf_path.write_bytes(b"alpha pdf fixture")
        self.other_path = self.documents_dir / "beta.pdf"
        self.other_path.write_bytes(b"beta pdf fixture")
        self.document_id = document_id_for(sha256_file(self.pdf_path), self.pdf_path.name)
        self.other_id = document_id_for(sha256_file(self.other_path), self.other_path.name)
        self.collection = FakeCollection({
            "alpha-1": self.metadata(self.pdf_path, self.document_id, 0),
            "alpha-2": self.metadata(self.pdf_path, self.document_id, 1),
            "beta-1": self.metadata(self.other_path, self.other_id, 0),
        })

    def tearDown(self):
        self.temp_dir.cleanup()

    @staticmethod
    def metadata(path, document_id, chunk_index):
        return {
            "document_id": document_id,
            "file_name": path.name,
            "source": path.name,
            "file_hash": sha256_file(path),
            "page": chunk_index + 1,
            "chunk_index": chunk_index,
        }

    def test_source_only_deletion_keeps_all_index_records(self):
        result = delete_source(self.collection, self.documents_dir, self.document_id)
        self.assertTrue(result["source_deleted"])
        self.assertFalse(self.pdf_path.exists())
        self.assertEqual(self.collection.count(), 3)
        inventory = list_documents(self.collection, self.documents_dir)
        alpha = next(item for item in inventory["documents"] if item["document_id"] == self.document_id)
        self.assertEqual(alpha["status"], "Source missing – still indexed")

    def test_index_only_deletion_preserves_source_and_other_document(self):
        result = delete_index(self.collection, self.documents_dir, self.document_id)
        self.assertEqual(result["deleted_chunks"], 2)
        self.assertTrue(result["index_verified_empty"])
        self.assertTrue(self.pdf_path.exists())
        self.assertEqual(set(self.collection.records), {"beta-1"})
        inventory = list_documents(self.collection, self.documents_dir)
        self.assertEqual(inventory["indexed_documents"], 1)
        self.assertEqual(inventory["chunks"], 1)
        self.assertEqual(inventory["source_files"], 2)

    def test_permanent_deletion_removes_source_and_chunks(self):
        result = delete_permanently(self.collection, self.documents_dir, self.document_id)
        self.assertTrue(result["success"])
        self.assertEqual(result["deleted_chunks"], 2)
        self.assertTrue(result["source_deleted"])
        self.assertFalse(self.pdf_path.exists())
        self.assertEqual(set(self.collection.records), {"beta-1"})

    def test_unknown_id_is_not_found(self):
        with self.assertRaises(DocumentNotFound):
            delete_index(self.collection, self.documents_dir, "a" * 64)

    def test_missing_source_can_still_have_its_index_removed(self):
        self.pdf_path.unlink()
        result = delete_index(self.collection, self.documents_dir, self.document_id)
        self.assertEqual(result["deleted_chunks"], 2)
        self.assertTrue(self.other_path.exists())

    def test_source_already_missing_is_reported_without_touching_index(self):
        self.pdf_path.unlink()
        result = delete_source(self.collection, self.documents_dir, self.document_id)
        self.assertTrue(result["source_already_missing"])
        self.assertEqual(self.collection.count(), 3)

    def test_missing_index_returns_zero_and_preserves_source(self):
        self.collection.records = {"beta-1": self.collection.records["beta-1"]}
        result = delete_index(self.collection, self.documents_dir, self.document_id)
        self.assertEqual(result["deleted_chunks"], 0)
        self.assertTrue(self.pdf_path.exists())

    def test_partial_index_failure_reports_count_and_keeps_source(self):
        self.collection.fail_after_deleting = 1
        result = delete_permanently(self.collection, self.documents_dir, self.document_id)
        self.assertFalse(result["success"])
        self.assertTrue(result["partial"])
        self.assertEqual(result["deleted_chunks"], 1)
        self.assertFalse(result["source_deleted"])
        self.assertTrue(self.pdf_path.exists())

    def test_source_delete_failure_reports_partial_index_removal(self):
        original_unlink = Path.unlink

        def fail_alpha_unlink(path, *args, **kwargs):
            if path.name == "alpha.pdf":
                raise PermissionError("simulated file lock")
            return original_unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", autospec=True, side_effect=fail_alpha_unlink):
            result = delete_permanently(self.collection, self.documents_dir, self.document_id)

        self.assertFalse(result["success"])
        self.assertTrue(result["partial"])
        self.assertEqual(result["deleted_chunks"], 2)
        self.assertFalse(result["source_deleted"])
        self.assertTrue(self.pdf_path.exists())
        self.assertEqual(set(self.collection.records), {"beta-1"})

    def test_changed_source_is_not_deleted_as_the_indexed_file(self):
        self.pdf_path.write_bytes(b"updated content")
        result = delete_permanently(self.collection, self.documents_dir, self.document_id)
        self.assertTrue(result["partial"])
        self.assertFalse(result["source_deleted"])
        self.assertTrue(self.pdf_path.exists())
        self.assertNotIn("alpha-1", self.collection.records)
        self.assertNotIn("alpha-2", self.collection.records)

    def test_legacy_source_metadata_remains_deletable_without_touching_other_records(self):
        from document_identity import legacy_document_id

        legacy_collection = FakeCollection({
            "legacy-1": {"source": "alpha.pdf", "page": 1, "chunk_id": 0},
            "orphan-1": {"page": 1},
        })
        result = delete_index(
            legacy_collection,
            self.documents_dir,
            legacy_document_id("alpha.pdf"),
        )
        self.assertEqual(result["deleted_chunks"], 1)
        self.assertEqual(set(legacy_collection.records), {"orphan-1"})

    def test_pdf_loader_and_chunker_attach_stable_document_identity(self):
        import fitz

        pdf_path = self.documents_dir / "identity.pdf"
        pdf = fitz.open()
        page = pdf.new_page()
        page.insert_text((72, 72), "Document identity metadata test.")
        pdf.save(pdf_path)
        pdf.close()

        pages = load_pdf(pdf_path)
        chunks = create_chunks(pages)
        expected_id = document_id_for(sha256_file(pdf_path), pdf_path.name)

        self.assertTrue(chunks)
        self.assertEqual({chunk["metadata"]["document_id"] for chunk in chunks}, {expected_id})
        self.assertTrue(all(chunk["metadata"]["file_hash"] == sha256_file(pdf_path) for chunk in chunks))
        self.assertTrue(all(chunk["metadata"]["file_name"] == pdf_path.name for chunk in chunks))
        self.assertEqual([chunk["metadata"]["chunk_index"] for chunk in chunks], list(range(len(chunks))))

    def test_removed_index_document_is_not_returned_by_vector_retrieval(self):
        client = chromadb.EphemeralClient()
        collection = client.create_collection(
            name=f"lifecycle_{uuid4().hex}",
            metadata={"hnsw:space": "cosine"},
        )
        alpha_id = document_id_for(sha256_file(self.pdf_path), self.pdf_path.name)
        beta_id = document_id_for(sha256_file(self.other_path), self.other_path.name)
        collection.add(
            ids=["alpha-chunk", "beta-chunk"],
            documents=["alpha content", "beta content"],
            embeddings=[[1.0, 0.0], [1.0, 0.0]],
            metadatas=[
                self.metadata(self.pdf_path, alpha_id, 0),
                self.metadata(self.other_path, beta_id, 0),
            ],
        )

        from retrieval import retriever

        with patch.object(retriever, "get_collection", return_value=collection), patch.object(
            retriever,
            "generate_query_embedding",
            return_value=[1.0, 0.0],
        ):
            before = retriever.retrieve_documents("content")
            result = delete_index(collection, self.documents_dir, alpha_id)
            after = retriever.retrieve_documents("content")

        self.assertEqual(len(before), 2)
        self.assertEqual(result["deleted_chunks"], 1)
        self.assertEqual([item["metadata"]["source"] for item in after], ["beta.pdf"])
        client.delete_collection(collection.name)


if __name__ == "__main__":
    unittest.main()
