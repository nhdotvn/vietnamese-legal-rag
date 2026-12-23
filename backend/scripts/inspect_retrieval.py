import argparse
from time import perf_counter

from app.hybrid_retrieval import search


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kiểm tra vector, keyword và hybrid retrieval."
    )
    parser.add_argument(
        "--question",
        required=True,
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--mode",
        choices=["vector", "keyword", "hybrid"],
        default="hybrid",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="Số ứng viên tối đa lấy từ mỗi nhánh.",
    )

    args = parser.parse_args()
    started = perf_counter()

    results = search(
        question=args.question,
        top_k=args.top_k,
        mode=args.mode,
        candidate_k=args.candidate_k,
    )

    elapsed = perf_counter() - started

    print(f"Câu hỏi: {args.question}")
    print(f"Chế độ: {args.mode}")
    print(f"Số child tìm được: {len(results)}")
    print(f"Thời gian: {elapsed:.2f}s")

    if not results:
        print("Không tìm được child phù hợp với cách tìm hiện tại.")
        return

    for index, result in enumerate(results, start=1):
        document_label = result.document_title

        if result.document_number:
            document_label += f" ({result.document_number})"

        print("\n" + "=" * 70)
        print(f"Kết quả {index}")
        print(
            f"Score ({result.score_kind}): "
            f"{result.score:.6f}"
        )
        print(f"Hạng vector: {result.vector_rank}")
        print(f"Hạng keyword: {result.keyword_rank}")
        print(f"Child ID: {result.chunk_id}")
        print(f"Luật: {document_label}")
        print(f"Điều: {result.parent_heading}")
        print(f"Child: {result.child_label}")
        print(f"Trang child: {result.page_start}-{result.page_end}")

        print("\nNội dung child:")
        print(result.child_content)


if __name__ == "__main__":
    main()
