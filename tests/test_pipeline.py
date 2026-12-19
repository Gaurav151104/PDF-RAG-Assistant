"""
Offline checks for the RAG pipeline. No API key and no model download needed:
a small keyword embedding stands in for the real one and a fake LLM echoes
its prompt.

    python -m unittest discover -s tests
"""
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.embeddings import Embeddings  # noqa: E402

from rag.pipeline import answer_question, build_index, ensure_index, format_sources  # noqa: E402


def make_pdf(pages):
    """Build a minimal valid PDF with one line of text per page."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET" if text else ""
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        objs.append("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {len(objs)} 0 R >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = "%PDF-1.4\n", []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF"
    return out.encode("latin-1")


class KeywordEmbeddings(Embeddings):
    WORDS = ["refund", "shipping", "warranty", "password"]

    def embed_query(self, text):
        return [0.01 + text.lower().count(w) for w in self.WORDS]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


class EchoLLM:
    def invoke(self, prompt):
        return SimpleNamespace(content=prompt.to_messages()[-1].content)


PDF = make_pdf(["Refund requests close after 30 days.",
                "Shipping takes five working days.",
                "The warranty lasts two years."])


class PipelineTest(unittest.TestCase):
    def test_index_counts_pages(self):
        index = build_index([("policy.pdf", PDF)], KeywordEmbeddings())
        self.assertEqual((index["pages"], index["chunks"]), (3, 3))

    def test_answer_uses_the_right_page_and_cites_it(self):
        index = build_index([("policy.pdf", PDF)], KeywordEmbeddings())
        reply, docs = answer_question("How long is the warranty?", index["vectorstore"], EchoLLM())
        self.assertIn("two years", reply)
        self.assertEqual(format_sources(docs)[0]["label"], "policy.pdf · page 3")

    def test_index_is_reused_until_files_change(self):
        state, emb = {}, KeywordEmbeddings()
        first = ensure_index([("a.pdf", PDF)], state, emb)
        state["messages"] = ["earlier question"]
        self.assertIs(ensure_index([("a.pdf", PDF)], state, emb), first)
        self.assertEqual(state["messages"], ["earlier question"])
        self.assertIsNot(ensure_index([("b.pdf", PDF)], state, emb), first)
        self.assertEqual(state["messages"], [])

    def test_pdf_without_text_is_rejected(self):
        with self.assertRaises(ValueError):
            build_index([("scan.pdf", make_pdf([""]))], KeywordEmbeddings())


if __name__ == "__main__":
    unittest.main()
