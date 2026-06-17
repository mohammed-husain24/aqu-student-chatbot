import os
import tempfile
import unittest
from pathlib import Path

from ilya.admissions import AdmissionsCatalog
from ilya.answering import IlyaAssistant
from ilya.config import AppConfig
from ilya.models import RetrievedChunk, StudentProfile
from ilya.i18n import detect_language
from ilya.profile import extract_profile_updates, looks_like_question


ROOT = Path(__file__).resolve().parents[1]


class DummyRetriever:
    def search(self, *args, **kwargs):
        return []

    def confidence_for(self, *args, **kwargs):
        return "low"


class DummyLLMClient:
    def generate(self, **kwargs):
        return None


class StaticRetriever:
    def __init__(self, results):
        self.results = results

    def search(self, *args, **kwargs):
        return list(self.results)

    def confidence_for(self, results):
        return "high" if results else "low"


class AssistantFlowTest(unittest.TestCase):
    def build_config(self) -> AppConfig:
        temp_dir = tempfile.mkdtemp()
        os.environ["ILYA_CACHE_DIR"] = temp_dir
        os.environ["ILYA_INDEX_DIR"] = os.path.join(temp_dir, "index")
        os.environ["ILYA_SESSION_DIR"] = os.path.join(temp_dir, "sessions")
        os.environ["ILYA_DATA_DIR"] = str(ROOT / "data")
        os.environ["ILYA_EMBEDDINGS_ENABLED"] = "0"
        return AppConfig.from_env(ROOT)

    def build_assistant(self) -> IlyaAssistant:
        config = self.build_config()
        catalog = AdmissionsCatalog(config)
        return IlyaAssistant(
            config=config,
            retriever=DummyRetriever(),
            catalog=catalog,
            llm_client=DummyLLMClient(),
        )

    def build_assistant_with_results(self, results) -> IlyaAssistant:
        config = self.build_config()
        catalog = AdmissionsCatalog(config)
        return IlyaAssistant(
            config=config,
            retriever=StaticRetriever(results),
            catalog=catalog,
            llm_client=DummyLLMClient(),
        )

    def test_profile_extraction_reads_score_and_stream(self) -> None:
        updates = extract_profile_updates("I got 85 in Tawjihi and I'm from the scientific stream.")
        self.assertEqual(updates["tawjihi_score"], 85.0)
        self.assertEqual(updates["stream"], "scientific")

    def test_profile_extraction_accepts_common_scientific_typo(self) -> None:
        updates = extract_profile_updates("scinetific")
        self.assertEqual(updates["stream"], "scientific")

    def test_detect_language_uses_fallback_for_numeric_reply(self) -> None:
        self.assertEqual(detect_language("75", fallback="ar"), "ar")

    def test_profile_extraction_does_not_make_name_from_stream_phrase(self) -> None:
        updates = extract_profile_updates("I got 85 in Tawjihi and I am from the scientific stream.")
        self.assertNotIn("name", updates)

    def test_profile_extraction_does_not_infer_stream_from_unrelated_question(self) -> None:
        updates = extract_profile_updates("Tell me about university housing.")
        self.assertNotIn("stream", updates)

    def test_mixed_intro_and_question_is_treated_as_question(self) -> None:
        self.assertTrue(looks_like_question("hi im mohammed i just passed tawjihi, what can i study"))

    def test_broad_apply_query_asks_degree_scope_then_recommends(self) -> None:
        assistant = self.build_assistant()
        profile = StudentProfile()

        first = assistant.respond(
            query="I got 85 in Tawjihi and I'm from the scientific stream.",
            profile=profile,
            ui_language="en",
        )
        profile.merge(first.profile_updates)

        second = assistant.respond(
            query="What can I apply to?",
            profile=profile,
            ui_language="en",
        )
        self.assertTrue(second.needs_clarification)
        self.assertEqual(second.pending_clarification["type"], "admissions_profile")
        self.assertEqual(second.pending_clarification["missing"], ["degree"])

        profile.merge(second.profile_updates)
        third = assistant.respond(
            query="bachelor",
            profile=profile,
            ui_language="en",
            pending_clarification=second.pending_clarification,
        )
        self.assertIn("These bachelor", third.answer)
        self.assertTrue(third.sources)

    def test_broad_query_without_score_and_stream_requests_them(self) -> None:
        assistant = self.build_assistant()
        answer = assistant.respond(
            query="hi im mohammed i just passed tawjihi, what can i study",
            profile=StudentProfile(),
            ui_language="en",
        )
        self.assertIn("Tawjihi or high school average", answer.answer)
        self.assertTrue(answer.needs_clarification)

    def test_arabic_broad_query_without_profile_requests_missing_fields(self) -> None:
        assistant = self.build_assistant()
        answer = assistant.respond(
            query="شو بقدر أدرس",
            profile=StudentProfile(),
            ui_language="ar",
        )
        self.assertTrue(answer.needs_clarification)
        self.assertIn("معدل", answer.answer)

    def test_specific_study_question_without_profile_stays_structured(self) -> None:
        assistant = self.build_assistant()
        answer = assistant.respond(
            query="can i study engineering?",
            profile=StudentProfile(),
            ui_language="en",
        )
        self.assertIn("I can list the published options and minimums", answer.answer)
        self.assertIn("minimum", answer.answer)
        self.assertTrue(answer.sources)

    def test_reasoning_question_explains_missing_inputs(self) -> None:
        assistant = self.build_assistant()
        answer = assistant.respond(
            query="but how did you know that without asking for my score",
            profile=StudentProfile(),
            ui_language="en",
        )
        self.assertIn("I did not confirm that you personally qualify yet", answer.answer)
        self.assertIn("published minimums", answer.answer)

    def test_slot_filling_continues_original_admissions_question(self) -> None:
        assistant = self.build_assistant()
        profile = StudentProfile()

        first = assistant.respond(query="what can i study", profile=profile, ui_language="en")
        self.assertTrue(first.needs_clarification)
        self.assertEqual(first.pending_clarification["type"], "admissions_profile")

        profile.merge(first.profile_updates)
        second = assistant.respond(
            query="85",
            profile=profile,
            ui_language="en",
            pending_clarification=first.pending_clarification,
        )
        self.assertIn("stream", second.answer.lower())
        self.assertTrue(second.needs_clarification)
        profile.merge(second.profile_updates)

        third = assistant.respond(
            query="scientific",
            profile=profile,
            ui_language="en",
            pending_clarification=second.pending_clarification,
        )
        self.assertIn("bachelor", third.answer.lower())
        self.assertTrue(third.needs_clarification)
        profile.merge(third.profile_updates)

        fourth = assistant.respond(
            query="bachelor",
            profile=profile,
            ui_language="en",
            pending_clarification=third.pending_clarification,
        )
        self.assertIn("These bachelor's options", fourth.answer)
        self.assertTrue(fourth.sources)

    def test_arabic_numeric_follow_up_stays_in_arabic(self) -> None:
        assistant = self.build_assistant()
        first = assistant.respond(query="شو بقدر أدرس؟", profile=StudentProfile(), ui_language="ar")
        second = assistant.respond(
            query="75",
            profile=StudentProfile(),
            ui_language="ar",
            pending_clarification=first.pending_clarification,
        )
        self.assertIn("أولًا", second.answer)

    def test_more_continues_recommendation_context(self) -> None:
        assistant = self.build_assistant()
        profile = StudentProfile(tawjihi_score=85.0, high_school_average=85.0, stream="scientific", degree_interest="bachelor")

        first = assistant.respond(
            query="what can i study",
            profile=profile,
            ui_language="en",
        )
        self.assertIn("These bachelor's options", first.answer)
        self.assertTrue(first.conversation_context)

        second = assistant.respond(
            query="more",
            profile=profile,
            ui_language="en",
            conversation_context=first.conversation_context,
        )
        self.assertIn("more bachelor's options", second.answer.lower())

    def test_broad_query_with_named_college_stays_scoped(self) -> None:
        assistant = self.build_assistant()
        profile = StudentProfile(tawjihi_score=75.0, high_school_average=75.0, stream="scientific", degree_interest="bachelor")

        first = assistant.respond(
            query="tell me what can i study in bard college",
            profile=profile,
            ui_language="en",
        )
        self.assertIn("Bard", first.answer)
        self.assertNotIn("Physiotherapy", first.answer)

        if first.conversation_context:
            second = assistant.respond(
                query="more",
                profile=profile,
                ui_language="en",
                conversation_context=first.conversation_context,
            )
            self.assertTrue("Bard" in second.answer or "clearest matching options" in second.answer)

    def test_arabic_more_continues_recommendation_context(self) -> None:
        assistant = self.build_assistant()
        profile = StudentProfile(tawjihi_score=85.0, high_school_average=85.0, stream="scientific", degree_interest="bachelor")

        first = assistant.respond(
            query="شو بقدر أدرس؟",
            profile=profile,
            ui_language="ar",
        )
        self.assertTrue(first.conversation_context)

        second = assistant.respond(
            query="المزيد",
            profile=profile,
            ui_language="ar",
            conversation_context=first.conversation_context,
        )
        self.assertIn("خيارات إضافية", second.answer)

    def test_more_after_single_diploma_result_returns_no_more_message(self) -> None:
        assistant = self.build_assistant()
        profile = StudentProfile(high_school_average=75.0, tawjihi_score=75.0, stream="literary", degree_interest="diploma")

        first = assistant.respond(
            query="شو بقدر أدرس؟",
            profile=profile,
            ui_language="ar",
        )
        self.assertIn("خيارات الدبلوم", first.answer)
        self.assertTrue(first.conversation_context)

        second = assistant.respond(
            query="زيدني",
            profile=profile,
            ui_language="ar",
            conversation_context=first.conversation_context,
        )
        self.assertIn("أوضح الخيارات", second.answer)

    def test_university_overview_filters_payment_noise(self) -> None:
        assistant = self.build_assistant_with_results(
            [
                RetrievedChunk(
                    text="جامعة القدس هي جامعة بحثية توفر التعليم الجامعي النوعي وتطرح أكثر من 120 برنامجاً.",
                    source_path="scraped/ar_admissions-registration-ar.txt",
                    source_url=None,
                    title="جامعة القدس",
                    language="ar",
                    doc_type="procedure",
                    score=0.82,
                ),
                RetrievedChunk(
                    text="فرع بنك فلسطين داخل حرم الجامعة الرئيس. رسوم الطلب 220 شيقل غير مستردة.",
                    source_path="scraped/ar_admissions-registration-ar.txt",
                    source_url=None,
                    title="دليل المستخدم",
                    language="ar",
                    doc_type="procedure",
                    score=0.79,
                ),
            ]
        )

        answer = assistant.respond(
            query="احكيلي عن الجامعة بجملتين",
            profile=StudentProfile(),
            ui_language="ar",
        )
        self.assertIn("جامعة القدس", answer.answer)
        self.assertNotIn("220", answer.answer)

    def test_scholarship_query_prefers_scholarship_content_over_contact_details(self) -> None:
        assistant = self.build_assistant_with_results(
            [
                RetrievedChunk(
                    text="توفير جامعة القدس لطلبتها أوسع برنامج مساعدات مالية، ويستفيد منه سنويًا أكثر من 55% من مجموع الطلبة.",
                    source_path="scraped/ar_aid-scholarships-ar.txt",
                    source_url=None,
                    title="المساعدات المالية والمنح الدراسية",
                    language="ar",
                    doc_type="scholarship",
                    score=0.88,
                ),
                RetrievedChunk(
                    text="مجمع شؤون الطلبة - هاتف - فاكس - معلومات الاتصال.",
                    source_path="scraped/ar_aid-scholarships-ar.txt",
                    source_url=None,
                    title="معلومات الاتصال",
                    language="ar",
                    doc_type="scholarship",
                    score=0.8,
                ),
            ]
        )
        answer = assistant.respond(
            query="المنح الجامعية",
            profile=StudentProfile(),
            ui_language="ar",
        )
        self.assertIn("55%", answer.answer)
        self.assertNotIn("هاتف", answer.answer)

    def test_specific_eligibility_uses_catalog_thresholds(self) -> None:
        assistant = self.build_assistant()
        profile = StudentProfile(tawjihi_score=85.0, high_school_average=85.0, stream="scientific")
        answer = assistant.respond(
            query="Can I apply to medicine?",
            profile=profile,
            ui_language="en",
        )
        self.assertIn("minimum 96.5%", answer.answer)
        self.assertIn("below this minimum", answer.answer)

    def test_greeting_bypasses_retrieval(self) -> None:
        assistant = self.build_assistant()
        answer = assistant.respond(query="hi", profile=StudentProfile(), ui_language="en")
        self.assertIn("I'm Ilya", answer.answer.replace("’", "'"))
        self.assertFalse(answer.sources)
        self.assertLess(len(answer.answer), 180)

    def test_name_memory_bypasses_retrieval(self) -> None:
        assistant = self.build_assistant()
        profile = StudentProfile()

        first = assistant.respond(query="my name is Lina", profile=profile, ui_language="en")
        profile.merge(first.profile_updates)

        second = assistant.respond(query="شو اسمي؟", profile=profile, ui_language="ar")
        self.assertIn("Lina", second.answer)
        self.assertFalse(second.sources)

    def test_profile_extraction_handles_cs_score_and_alias(self) -> None:
        updates = extract_profile_updates("i got 84 can i enter cs")
        self.assertEqual(updates["high_school_average"], 84.0)
        self.assertEqual(updates["tawjihi_score"], 84.0)
        self.assertEqual(updates["intended_program"], "Computer Science")

    def test_program_alias_does_not_set_scientific_stream(self) -> None:
        updates = extract_profile_updates("comp science")
        self.assertEqual(updates["intended_program"], "Computer Science")
        self.assertNotIn("stream", updates)

    def test_score_phrase_saves_average_and_tawjihi(self) -> None:
        updates = extract_profile_updates("my score 75")
        self.assertEqual(updates["high_school_average"], 75.0)
        self.assertEqual(updates["tawjihi_score"], 75.0)

    def test_commercial_stream_is_not_a_name(self) -> None:
        updates = extract_profile_updates("commercial stream")
        self.assertEqual(updates["stream"], "commercial")
        self.assertNotIn("name", updates)

    def test_tawjihi_score_and_scientific_stream_in_one_phrase(self) -> None:
        updates = extract_profile_updates("my tawjihi is 95 scientific")
        self.assertEqual(updates["tawjihi_score"], 95.0)
        self.assertEqual(updates["high_school_average"], 95.0)
        self.assertEqual(updates["stream"], "scientific")

    def test_contextual_cs_eligibility_uses_saved_program(self) -> None:
        assistant = self.build_assistant()
        profile = StudentProfile()
        context = {}

        for query in ["I want CS", "my score is 85", "scientific"]:
            answer = assistant.respond(query=query, profile=profile, ui_language="en", conversation_context=context)
            profile.merge(answer.profile_updates)
            context = answer.conversation_context or context

        final = assistant.respond(query="do I qualify?", profile=profile, ui_language="en", conversation_context=context)
        self.assertIn("Computer Science", final.answer)
        self.assertNotIn("Faculty of Engineering", final.answer)

    def test_contextual_law_eligibility_uses_saved_program(self) -> None:
        assistant = self.build_assistant()
        profile = StudentProfile()
        context = {}

        first = assistant.respond(query="can i study law", profile=profile, ui_language="en", conversation_context=context)
        profile.merge(first.profile_updates)
        context = first.conversation_context or context
        for query in ["my average 75", "literary student"]:
            answer = assistant.respond(query=query, profile=profile, ui_language="en", conversation_context=context)
            profile.merge(answer.profile_updates)
            context = answer.conversation_context or context

        final = assistant.respond(query="do i qualify?", profile=profile, ui_language="en", conversation_context=context)
        self.assertIn("Law", final.answer)
        self.assertIn("minimum 75%", final.answer)

    def test_source_request_reuses_previous_sources(self) -> None:
        assistant = self.build_assistant()
        profile = StudentProfile(tawjihi_score=75.0, high_school_average=75.0, stream="literary")

        first = assistant.respond(query="can i study law", profile=profile, ui_language="en")
        second = assistant.respond(
            query="source please",
            profile=profile,
            ui_language="en",
            conversation_context=first.conversation_context,
        )
        self.assertTrue(first.sources)
        self.assertEqual([source.href for source in first.sources], [source.href for source in second.sources])
        self.assertIn("previous answer", second.answer)

    def test_short_follow_up_uses_previous_topic(self) -> None:
        assistant = self.build_assistant_with_results(
            [
                RetrievedChunk(
                    text="University housing provides student residence facilities, a quiet educational environment, and services for students.",
                    source_path="scraped/en_housing.txt",
                    source_url="https://www.alquds.edu/en/housing/",
                    title="Housing",
                    language="en",
                    doc_type="housing",
                    score=0.9,
                )
            ]
        )
        profile = StudentProfile()
        first = assistant.respond(query="Tell me about university housing.", profile=profile, ui_language="en")
        second = assistant.respond(
            query="answer short",
            profile=profile,
            ui_language="en",
            conversation_context=first.conversation_context,
        )
        self.assertLessEqual(len(second.answer), 650)
        self.assertTrue(second.sources)


if __name__ == "__main__":
    unittest.main()
