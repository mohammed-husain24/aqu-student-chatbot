# Ilya Retrieval Evaluation Report

## Summary

- Total tests: 108
- Passed: 88
- Failed: 20
- Pass rate: 81.5%
- Top results checked per question: 5
- Evaluation target: retrieval only, before answer generation

## Category Pass Rates

| Category | Passed | Total | Pass rate |
| --- | ---: | ---: | ---: |
| academic_calendar | 4 | 6 | 66.7% |
| accepted_certificates | 6 | 6 | 100.0% |
| admissions | 5 | 6 | 83.3% |
| bachelor_programs | 6 | 6 | 100.0% |
| campus_life | 4 | 6 | 66.7% |
| diploma_programs | 6 | 6 | 100.0% |
| faculties_departments | 6 | 6 | 100.0% |
| fees | 6 | 6 | 100.0% |
| general_university_services | 4 | 6 | 66.7% |
| housing | 6 | 6 | 100.0% |
| international_exchange | 4 | 6 | 66.7% |
| library | 3 | 6 | 50.0% |
| registration_procedures | 6 | 6 | 100.0% |
| required_documents | 4 | 6 | 66.7% |
| scholarships | 5 | 6 | 83.3% |
| student_affairs | 6 | 6 | 100.0% |
| study_abroad | 1 | 6 | 16.7% |
| tawjihi_score_eligibility | 6 | 6 | 100.0% |

## Common Failure Patterns

- none of the expected keywords appeared in the top 3 retrieved chunks: 19
- expected source category 'international' not found in top 3: 7
- expected source category 'library' not found in top 3: 3
- expected source category 'procedure' not found in top 3: 2
- expected source category 'campus_life' not found in top 3: 2
- expected source category 'student_services' not found in top 3: 2
- expected source category 'admissions_policy' not found in top 3: 1
- expected source category 'scholarship' not found in top 3: 1
- noisy source category appeared in top results: 1
- expected source category 'academic_calendar' not found in top 3: 1

## Top Noisy Sources

- news: STUDY ABROAD OPPORTUNITIES (scraped/en_category_international-academic-relations_study-abroad-opportunities.txt): 1

## Failed Examples

### ar_admissions_004 - admissions

- Language: ar
- Question: كيف بقدر أقدم لجامعة القدس؟
- Expected source category: admissions_policy
- Expected keywords: القبول, طلب الالتحاق, توجيهي
- Reasons: expected source category 'admissions_policy' not found in top 3; none of the expected keywords appeared in the top 3 retrieved chunks
- Top sources:
  - #1 [admissions_catalog] score=0.410 title=كلية القدس بارد للآداب والعلوم path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #2 [admissions_catalog] score=0.394 title=برامج البكالوريوس المطروحة للفصل الدراسي الثاني 2026/2025 path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #3 [admissions_catalog] score=0.394 title=مكان الدراسة path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #4 [admissions_catalog] score=0.394 title=الكلية path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #5 [admissions_catalog] score=0.394 title=العلوم الطبيعية path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt

### en_required_documents_003 - required_documents

- Language: en
- Question: What papers are required for transfer students?
- Expected source category: procedure
- Expected keywords: transfer students, documents, transcript
- Reasons: expected source category 'procedure' not found in top 3; none of the expected keywords appeared in the top 3 retrieved chunks
- Top sources:
  - #1 [admissions_catalog] score=0.458 title=Humanities: path=scraped/en_admissions-registration_admissions_bachelors-program_offered-programs.txt
  - #2 [admissions_catalog] score=0.458 title=College of Science and Technology: path=scraped/en_admissions-registration_admissions_bachelors-program_offered-programs.txt
  - #3 [scholarship] score=0.422 title=Submit the Electronic Admission Application to AQU through the link: path=scraped/en_aid-scholarships.txt
  - #4 [admissions_catalog] score=0.410 title=Conditional admission for matriculation students: path=scraped/en_admissions-registration_admissions_bachelors-program_offered-programs.txt
  - #5 [admissions_catalog] score=0.394 title=Faculty of Business and Economics: path=scraped/en_admissions-registration_admissions_bachelors-program_offered-programs.txt

### ar_required_documents_006 - required_documents

- Language: ar
- Question: شو أوراق الطالب المحول؟
- Expected source category: procedure
- Expected keywords: الطالب المحول, وثائق, كشف علامات
- Reasons: expected source category 'procedure' not found in top 3; none of the expected keywords appeared in the top 3 retrieved chunks
- Top sources:
  - #1 [admissions_policy] score=0.430 title=SAT -AP رشوط القبول لكلية الطب البرشي لحملة شهادةثانياً: path=scraped/wp-content_uploads_2026_03_admission-bulletin-march-2026_pdf.pdf
  - #2 [admissions_policy] score=0.430 title=جامعة القدس املحتاجني بنسب وقيم متفاوتة وخاضعة لرشوط path=scraped/wp-content_uploads_2026_03_admission-bulletin-march-2026_pdf.pdf
  - #3 [admissions_policy] score=0.430 title=أو بــالرشوط واملعــايري املتعــارف عليهــا ومــن ثــم يتقــدم path=scraped/wp-content_uploads_2026_03_admission-bulletin-march-2026_pdf.pdf
  - #4 [admissions_policy] score=0.430 title=الــطالب للمنحــة وتقــوم لجنــة باالختيــار منهــم وعرضهــا path=scraped/wp-content_uploads_2026_03_admission-bulletin-march-2026_pdf.pdf
  - #5 [admissions_policy] score=0.430 title=االجتامعــي والوثائــق الثبوتيــة آخذيــن باالعتبــار رشوط path=scraped/wp-content_uploads_2026_03_admission-bulletin-march-2026_pdf.pdf

### ar_scholarships_006 - scholarships

- Language: ar
- Question: كيف بقدم على منحة؟
- Expected source category: scholarship
- Expected keywords: منحة, مساعدات, الطلبة
- Reasons: expected source category 'scholarship' not found in top 3; none of the expected keywords appeared in the top 3 retrieved chunks
- Top sources:
  - #1 [admissions_catalog] score=0.430 title=الحصول على شهادة الثانوية العامة بالفرع العلمي path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #2 [admissions_catalog] score=0.410 title=علم الحاسوب (مشروط) path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #3 [admissions_catalog] score=0.410 title=السنة التحضيرية (للمقدسيين فقط) path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #4 [admissions_catalog] score=0.410 title=حــــرم ابوديس path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #5 [admissions_catalog] score=0.410 title=جميع الفروع path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt

### en_academic_calendar_003 - academic_calendar

- Language: en
- Question: I need dates for the academic year.
- Expected source category: academic_calendar
- Expected keywords: academic year, calendar, semester
- Reasons: noisy source category appeared in top results
- Top sources:
  - #1 [academic_calendar] score=0.530 title=ACADEMIC CALENDAR path=scraped/en_academic-calendar.txt
  - #2 [news] score=0.510 title=STUDY ABROAD OPPORTUNITIES path=scraped/en_category_international-academic-relations_study-abroad-opportunities.txt
  - #3 [admissions_catalog] score=0.490 title=Conditional admission for matriculation students: path=scraped/en_admissions-registration_admissions_bachelors-program_offered-programs.txt
  - #4 [admissions_catalog] score=0.490 title=Master's Offered Programs - Al-Quds University path=scraped/en_admissions-registration_admissions_masters-program_masters-offered-programs.txt
  - #5 [admissions_catalog] score=0.490 title=LATEST NEWS path=scraped/en_admissions-registration_admissions_masters-program_masters-offered-programs.txt

### ar_academic_calendar_004 - academic_calendar

- Language: ar
- Question: وين التقويم الأكاديمي؟
- Expected source category: academic_calendar
- Expected keywords: التقويم الأكاديمي, الفصل, العام الأكاديمي
- Reasons: expected source category 'academic_calendar' not found in top 3; none of the expected keywords appeared in the top 3 retrieved chunks
- Top sources:
  - #1 [admissions_catalog] score=0.437 title=الحصول على شهادة الثانوية العامة بالفرع العلمي path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #2 [admissions_policy] score=0.383 title=االلــكرتوين حيــث يقــوم الــطالب بتعبئــة وتحديــث بياناتهــم path=scraped/wp-content_uploads_2026_03_admission-bulletin-march-2026_pdf.pdf
  - #3 [scholarship] score=0.363 title=بامكانك تحويل قيمة المساعدة عبر العناوين البنكية التالية: path=scraped/ar_aid-scholarships-ar.txt
  - #4 [admissions_policy] score=0.357 title=االجتامعــي والوثائــق الثبوتيــة آخذيــن باالعتبــار رشوط path=scraped/wp-content_uploads_2026_03_admission-bulletin-march-2026_pdf.pdf
  - #5 [admissions_policy] score=0.357 title=مــن قبــل مركــز تكنولوجيــا املعلومــات يف الجامعــة بحيــث path=scraped/wp-content_uploads_2026_03_admission-bulletin-march-2026_pdf.pdf

### ar_library_004 - library

- Language: ar
- Question: احكيلي عن مكتبة الجامعة.
- Expected source category: library
- Expected keywords: المكتبة, الكتب, المصادر
- Reasons: expected source category 'library' not found in top 3; none of the expected keywords appeared in the top 3 retrieved chunks
- Top sources:
  - #1 [scholarship] score=0.430 title=الإعلان لطلبة الجامعة عن توفير منح ومساعدات دراسية path=scraped/ar_aid-scholarships-ar.txt
  - #2 [admissions_policy] score=0.430 title=يتم اإلعالن عن بدء تقديم طلبات القروض وآليتها path=scraped/wp-content_uploads_2026_03_admission-bulletin-march-2026_pdf.pdf
  - #3 [admissions_policy] score=0.430 title=صفحة دائرة املساعدات الطالبية عىل موقع الجامعة عىل path=scraped/wp-content_uploads_2026_03_admission-bulletin-march-2026_pdf.pdf
  - #4 [admissions_catalog] score=0.410 title=برامج البكالوريوس المطروحة للفصل الدراسي الثاني 2026/2025 path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #5 [admissions_catalog] score=0.410 title=مكان الدراسة path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt

### ar_library_005 - library

- Language: ar
- Question: هل المكتبة فيها مصادر إلكترونية؟
- Expected source category: library
- Expected keywords: المكتبة, مصادر إلكترونية, قواعد بيانات
- Reasons: expected source category 'library' not found in top 3; none of the expected keywords appeared in the top 3 retrieved chunks
- Top sources:
  - #1 [admissions_catalog] score=0.394 title=برامج البكالوريوس المطروحة للفصل الدراسي الثاني 2026/2025 path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #2 [admissions_catalog] score=0.394 title=مكان الدراسة path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #3 [admissions_catalog] score=0.394 title=الكلية path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #4 [admissions_catalog] score=0.394 title=علمي, صناعي, تكنولوجيا المعلومات path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #5 [procedure] score=0.354 title=أهـلاً بكـــم فـــي دائرة القبول والتسجيل path=scraped/ar_admissions-registration-ar_registration-ar.txt

### ar_library_006 - library

- Language: ar
- Question: وين خدمات المكتبة للطلاب؟
- Expected source category: library
- Expected keywords: خدمات المكتبة, الطلاب, المصادر
- Reasons: expected source category 'library' not found in top 3; none of the expected keywords appeared in the top 3 retrieved chunks
- Top sources:
  - #1 [admissions_policy] score=0.350 title=االلــكرتوين حيــث يقــوم الــطالب بتعبئــة وتحديــث بياناتهــم path=scraped/wp-content_uploads_2026_03_admission-bulletin-march-2026_pdf.pdf
  - #2 [admissions_catalog] score=0.330 title=برامج البكالوريوس المطروحة للفصل الدراسي الثاني 2026/2025 path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #3 [admissions_catalog] score=0.330 title=مكان الدراسة path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #4 [admissions_catalog] score=0.330 title=الكلية path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #5 [admissions_catalog] score=0.330 title=اقتصاد والتمويل الإسلامي path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt

### en_campus_life_001 - campus_life

- Language: en
- Question: What is campus life like at Al-Quds University?
- Expected source category: campus_life
- Expected keywords: Life at AQU, campus, students
- Reasons: expected source category 'campus_life' not found in top 3; none of the expected keywords appeared in the top 3 retrieved chunks
- Top sources:
  - #1 [admissions_catalog] score=0.560 title=Master's Offered Programs - Al-Quds University path=scraped/en_admissions-registration_admissions_masters-program_masters-offered-programs.txt
  - #2 [admissions_catalog] score=0.540 title=LATEST NEWS path=scraped/en_admissions-registration_admissions_masters-program_masters-offered-programs.txt
  - #3 [admissions_catalog] score=0.530 title=BACHELOR'S DEGREE PROGRAMS OFFERED path=scraped/en_admissions-registration_admissions_bachelors-program_offered-programs.txt
  - #4 [admissions_catalog] score=0.510 title=Natural Sciences: path=scraped/en_admissions-registration_admissions_bachelors-program_offered-programs.txt
  - #5 [housing] score=0.510 title=COMFORTABLE LIVING ENVIRONMENT path=scraped/our_services_housing.txt

### ar_campus_life_004 - campus_life

- Language: ar
- Question: كيف الحياة الجامعية في جامعة القدس؟
- Expected source category: campus_life
- Expected keywords: الحياة الجامعية, الحرم, الطلبة
- Reasons: expected source category 'campus_life' not found in top 3; none of the expected keywords appeared in the top 3 retrieved chunks
- Top sources:
  - #1 [admissions_catalog] score=0.490 title=برامج البكالوريوس المطروحة للفصل الدراسي الثاني 2026/2025 path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #2 [admissions_catalog] score=0.490 title=مكان الدراسة path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #3 [admissions_catalog] score=0.490 title=الكلية path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #4 [admissions_catalog] score=0.490 title=برامج الماجستير المطروحة - Al-Quds University path=scraped/ar_admissions-registration-ar_admissions-ar_masters-program-ar_masters-offered-programs-ar.txt
  - #5 [admissions_catalog] score=0.490 title=الكلية/ المعهد path=scraped/ar_admissions-registration-ar_admissions-ar_masters-program-ar_masters-offered-programs-ar.txt

### ar_international_exchange_004 - international_exchange

- Language: ar
- Question: أنا طالب دولي، من وين أبدأ؟
- Expected source category: international
- Expected keywords: دولي, التبادل, الطلاب
- Reasons: expected source category 'international' not found in top 3; none of the expected keywords appeared in the top 3 retrieved chunks
- Top sources:
  - #1 [admissions_catalog] score=0.437 title=برامج البكالوريوس المطروحة للفصل الدراسي الثاني 2026/2025 path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #2 [admissions_catalog] score=0.437 title=مكان الدراسة path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #3 [admissions_catalog] score=0.437 title=الكلية path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #4 [admissions_catalog] score=0.437 title=الحصول على شهادة الثانوية العامة بالفرع العلمي path=scraped/ar_admissions-registration-ar_admissions-ar_bachelors-program-ar_offered-programs-ar.txt
  - #5 [admissions_policy] score=0.437 title=االلــكرتوين حيــث يقــوم الــطالب بتعبئــة وتحديــث بياناتهــم path=scraped/wp-content_uploads_2026_03_admission-bulletin-march-2026_pdf.pdf

## Recommended Retrieval Improvements

- Review `study_abroad` queries: pass rate is 16.7%; inspect expected category boosts and source classification.
- Review `library` queries: pass rate is 50.0%; inspect expected category boosts and source classification.
- Review `academic_calendar` queries: pass rate is 66.7%; inspect expected category boosts and source classification.
- Review `campus_life` queries: pass rate is 66.7%; inspect expected category boosts and source classification.
- Review `general_university_services` queries: pass rate is 66.7%; inspect expected category boosts and source classification.
- Strengthen down-ranking or filtering for the noisy source paths listed above.
- Add more targeted keywords or source-category boosts only after confirming failures are real.
