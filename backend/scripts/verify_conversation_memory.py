"""Exercise durable sessions, sourced facts, conflicts, and bounded context."""

from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.conversation_store import (
    ConversationStore,
    SessionNotFoundError,
    SessionRevisionConflictError,
)
from app.models import ConversationFact, ConversationMessage


def main() -> None:
    store = ConversationStore()
    first_id: UUID | None = None
    second_id: UUID | None = None
    try:
        first = store.create_session("Kiểm tra memory bền vững")
        first_id = first.id
        user_message = store.append_message(
            first.id,
            "user",
            "Tôi đang thuê nhà ở Quận 1.",
            expected_revision=0,
        )
        store.append_message(
            first.id,
            "assistant",
            "Bạn muốn hỏi thông tin nào về nơi thuê?",
            status="answered",
            citations=({"chunk_id": "memory-test-source"},),
        )
        original_fact = store.record_user_fact(
            first.id,
            user_message.id,
            "địa chỉ thuê nhà",
            "Quận 1",
        )
        assert original_fact.status == "active"

        correction = store.append_message(
            first.id,
            "user",
            "Tôi nhầm, nhà thuê ở Quận 3.",
        )
        conflict_fact = store.record_user_fact(
            first.id,
            correction.id,
            "địa chỉ thuê nhà",
            "Quận 3",
        )
        assert conflict_fact.status == "conflict_pending"

        conflict_context = store.build_memory_context(
            first.id,
            "Tôi đang thuê nhà ở quận nào?",
        )
        assert "status=active" in conflict_context.rendered_text
        assert "status=conflict_pending" in conflict_context.rendered_text
        assert "not legal evidence" in conflict_context.rendered_text

        resolved_fact = store.resolve_fact_conflict(
            first.id,
            conflict_fact.id,
            correction.id,
            accept=True,
        )
        assert resolved_fact.status == "active"
        current_facts = store.list_facts(first.id)
        assert len(current_facts) == 1
        assert current_facts[0].fact_value == "Quận 3"

        store.set_summary(
            first.id,
            "Người dùng hỏi về nhà thuê ở Quận 3.",
        )
        bounded_context = store.build_memory_context(
            first.id,
            "Nhà thuê ở quận nào?",
            max_token_upper_bound=512,
            recent_message_limit=2,
        )
        assert bounded_context.summary is not None
        assert "Quận 3" in bounded_context.rendered_text
        assert (
            bounded_context.token_upper_bound
            <= bounded_context.max_token_upper_bound
        )

        second = store.create_session("Session khác")
        second_id = second.id
        second_user = store.append_message(
            second.id,
            "user",
            "Tôi đang thuê nhà ở Quận 9.",
        )
        store.record_user_fact(
            second.id,
            second_user.id,
            "địa chỉ thuê nhà",
            "Quận 9",
        )
        second_context = store.build_memory_context(
            second.id,
            "Nhà thuê ở quận nào?",
        )
        assert "Quận 9" in second_context.rendered_text
        assert "Quận 3" not in second_context.rendered_text

        reloaded_store = ConversationStore(store.engine)
        reloaded = reloaded_store.get_session(first.id)
        reloaded_messages = reloaded_store.list_messages(first.id)
        assert reloaded.revision >= 6
        assert len(reloaded_messages) == 3
        assert reloaded_messages[1].citations[0]["chunk_id"] == (
            "memory-test-source"
        )
        assert reloaded_store.list_messages(first.id, after_sequence=2)[0].id == (
            correction.id
        )

        try:
            store.append_message(
                first.id,
                "user",
                "Không được ghi với revision cũ.",
                expected_revision=0,
            )
        except SessionRevisionConflictError:
            pass
        else:
            raise AssertionError("Stale session revision was accepted.")

        store.delete_session(first.id)
        first_id = None
        with Session(store.engine) as db:
            message_count = db.scalar(
                select(func.count())
                .select_from(ConversationMessage)
                .where(ConversationMessage.session_id == first.id)
            )
            fact_count = db.scalar(
                select(func.count())
                .select_from(ConversationFact)
                .where(ConversationFact.session_id == first.id)
            )
        assert message_count == 0
        assert fact_count == 0

        store.delete_session(second.id)
        second_id = None

        print("Conversation memory integration checks passed.")
        print(f"Session revision after writes: {reloaded.revision}")
        print(f"Messages persisted across store instance: {len(reloaded_messages)}")
        print(
            "Conflict flow: active fact preserved, conflicting value pending, "
            "explicitly accepted correction became active."
        )
        print(
            "Context bound: "
            f"{bounded_context.token_upper_bound}/"
            f"{bounded_context.max_token_upper_bound} UTF-8 bytes."
        )
        print("Session facts are isolated.")
        print("Deleting a session cascades to its messages and facts.")
    finally:
        if first_id is not None:
            try:
                store.delete_session(first_id)
            except SessionNotFoundError:
                pass
        if second_id is not None:
            try:
                store.delete_session(second_id)
            except SessionNotFoundError:
                pass


if __name__ == "__main__":
    main()
