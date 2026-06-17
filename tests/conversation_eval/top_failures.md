# Top Conversation Failures

This file focuses on the 20 scenarios with the highest lightweight review score. It is meant to guide manual review, not to prove exact root cause.

## 1. conv_032 - English friend score

- Topic: `friend_score`
- Conversation type: `friend_context`
- Review score: 7
- Failed/review flags: profile_memory_ok, stream_saved_correctly, score_saved_correctly, answer_is_concise_enough
- Why it failed: profile_memory_ok=no, stream_saved_correctly=no, score_saved_correctly=no, answer_is_concise_enough=review
- Likely cause: Student facts may not be extracted or retained correctly.
- Suggested fix type: profile extraction

### Exact Bad Assistant Turns

#### Turn 5

- User: he is literary
- Issue: possibly too long
- Assistant: - Abu Dis
Faculty of Engineering
The Equivalent track, in all disciplines:
Provided that an average of 85% or higher in the basic subjects in the Tawjihi certificate: mathematics, physics, and chemistry
75%
Scientific, Industrial, Information Technology
Abu Dis
- Bachelor's Degree Programs Offered - Al-Quds University
BACHELOR'S DEGREE PROGRAMS OFFERED
Bachelor's Degree Programs Offered
Bachelor’s Degree Programs Offered for the First Semester 2025/2026
Place of Study
Faculty
Specialization
Minimum High School Average
High School Stream (Tawjihi)
Abu Dis
College of Da'wah and Fundamentals of Religion
- Da’wa & Fund.
- Of Religion
- Jurisprudence and Legislation
%65
All Branches
Abu Dis
College of Da'wah and Fundamentals of Religion
- Islamic Economics and Finance
%70
All Branches
Abu Dis
College of Quran and Islamic Studies
- Quran and Islamic Studies
%65
All Branches
Abu Dis
College of Da'wah and Fundamentals of Religion
- Preparatory Year (Jerusalemites only)
%60
All Branches
Abu Dis
Al-Quds Bard College of Arts and Sciences
- Faculty of Engineering:
Dual Studies Programs
Conditional admission for matriculation students:
Electrical Engineering, Industrial Engineering
%75
Scientific, Industrial, Information Technology
Abu Dis
Faculty of Law
Law
%75
Scientific, Arts, Sharia
Beit Hanina
Faculty of Law
Law/ Sub-Law of Israel
%75
Scientific, Arts, Sharia
Abu Dis
Faculty of Educational Sciences
- Psychology
- Primary Education
- Kindergarten
- Special Education
Note: Admission to the above majors will be after the completion of the first academic year (two semesters) and the fulfillment of the conditions of specialization, meaning that the student's specialization in the first academic year is (general).

## 2. conv_064 - Arabic friend score

- Topic: `friend_score`
- Conversation type: `friend_context`
- Review score: 7
- Failed/review flags: profile_memory_ok, stream_saved_correctly, score_saved_correctly, answer_is_concise_enough
- Why it failed: profile_memory_ok=no, stream_saved_correctly=no, score_saved_correctly=no, answer_is_concise_enough=review
- Likely cause: Student facts may not be extracted or retained correctly.
- Suggested fix type: profile extraction

### Exact Bad Assistant Turns

#### Turn 5

- User: شو بقدر يدرس؟
- Issue: possibly too long; source does not match expected topic
- Assistant: - 52027/2026 وس للفصل األول�التخصصات المطروحة لدرجة البكالوري
مكان الدراسةالكلية التخصصالحد األدىن
ملعدل
الثانوية
العامةفرع الثانوية
العامة
حــــرم أبوديسكلية العلوم
والتكنولوجياالعلوم الحياتية% 70
علمي، صناعي،
تكنولوجياالعلوم الحياتية (مرشوط)
% كحد أدىن مع 70 الحصول عىل معدل تراكمي ال يقل عنبرشط
العام الدرايس األول .نهاية %65
- % كحد أدىن مع 70 الحصول عىل معدل تراكمي ال يقل عنبرشط
العام الدرايس األول .نهاية %65
الرياضيات% 65
علم الحاسوب% 75
علم الحاسوب - مسار االمن السيرباين% 75
)علم الحاسوب (مرشوط
% كحد أدىن يف مساق مقدمة إىل 75 مرشوط بالحصول عىل معدل
- يتم قبول الطلبة (يف جميع التخصصات ما عدا الطب البرشي) وفقاً ملعدالتهم املئوية التي تم احتسابها حسب رشوط معادلة اوالً:
ووزارة الرتبية والتعليم العايل الفلسطينية.
- SAT -AP رشوط القبول لكلية الطب البرشي لحملة شهادةثانياً:
.1200 وهام الرياضيات والقراءة التحليلية بحيث يكون مجموع العالمة فيهام SAT1 .

## 3. conv_080 - Mixed friend score

- Topic: `friend_score`
- Conversation type: `friend_context`
- Review score: 7
- Failed/review flags: profile_memory_ok, stream_saved_correctly, score_saved_correctly, answer_is_concise_enough
- Why it failed: profile_memory_ok=no, stream_saved_correctly=no, score_saved_correctly=no, answer_is_concise_enough=review
- Likely cause: Student facts may not be extracted or retained correctly.
- Suggested fix type: profile extraction

### Exact Bad Assistant Turns

#### Turn 4

- User: he is commercial
- Issue: possibly too long
- Assistant: - Abu Dis
Faculty of Engineering
The Equivalent track, in all disciplines:
Provided that an average of 85% or higher in the basic subjects in the Tawjihi certificate: mathematics, physics, and chemistry
75%
Scientific, Industrial, Information Technology
Abu Dis
- Bachelor's Degree Programs Offered - Al-Quds University
BACHELOR'S DEGREE PROGRAMS OFFERED
Bachelor's Degree Programs Offered
Bachelor’s Degree Programs Offered for the First Semester 2025/2026
Place of Study
Faculty
Specialization
Minimum High School Average
High School Stream (Tawjihi)
Abu Dis
College of Da'wah and Fundamentals of Religion
- Da’wa & Fund.
- Of Religion
- Jurisprudence and Legislation
%65
All Branches
Abu Dis
College of Da'wah and Fundamentals of Religion
- Islamic Economics and Finance
%70
All Branches
Abu Dis
College of Quran and Islamic Studies
- Quran and Islamic Studies
%65
All Branches
Abu Dis
College of Da'wah and Fundamentals of Religion
- Preparatory Year (Jerusalemites only)
%60
All Branches
Abu Dis
Al-Quds Bard College of Arts and Sciences
- Faculty of Engineering:
Dual Studies Programs
Conditional admission for matriculation students:
Electrical Engineering, Industrial Engineering
%75
Scientific, Industrial, Information Technology
Abu Dis
Faculty of Law
Law
%75
Scientific, Arts, Sharia
Beit Hanina
Faculty of Law
Law/ Sub-Law of Israel
%75
Scientific, Arts, Sharia
Abu Dis
Faculty of Educational Sciences
- Psychology
- Primary Education
- Kindergarten
- Special Education
Note: Admission to the above majors will be after the completion of the first academic year (two semesters) and the fulfillment of the conditions of specialization, meaning that the student's specialization in the first academic year is (general).

## 4. conv_042 - Arabic medicine

- Topic: `medicine`
- Conversation type: `specific_eligibility`
- Review score: 5
- Failed/review flags: topic_continuity_ok, score_applied_to_correct_program, answer_is_concise_enough
- Why it failed: topic_continuity_ok=no, score_applied_to_correct_program=no, answer_is_concise_enough=review
- Likely cause: Answer shape may be too long, too generic, or not student-friendly.
- Suggested fix type: answer formatting

### Exact Bad Assistant Turns

#### Turn 5

- User: شو الأوراق المطلوبة؟
- Issue: possibly too long
- Assistant: - لمعادلة البجروت بالفرع الأدبي يجب ان يكون الطالب حاصلاً على (4 وحدات) في مادة اللغة العربية وآدابها وتعتبر وحدة الدين الاسلامي كوحدة اللغة العربية عند احتساب وحدات اللغة العربية
حساب المعدل: مجموع(عدد وحدات الموضوعX علامة الموضوع )/عدد وحدات البجروت.
- الشهادة المطلوبة :
لا يتم طلب اي نوع من انواع الترجمة او التصديق للجامعة ونكتفي بالشهادة باللغة العبرية.
- 52027/2026 وس للفصل األول�التخصصات المطروحة لدرجة البكالوري
مكان الدراسةالكلية التخصصالحد األدىن
ملعدل
الثانوية
العامةفرع الثانوية
العامة
حــــرم أبوديسكلية العلوم
والتكنولوجياالعلوم الحياتية% 70
علمي، صناعي،
تكنولوجياالعلوم الحياتية (مرشوط)
% كحد أدىن مع 70 الحصول عىل معدل تراكمي ال يقل عنبرشط
العام الدرايس األول .نهاية %65
- % كحد أدىن مع 70 الحصول عىل معدل تراكمي ال يقل عنبرشط
العام الدرايس األول .نهاية %65
الرياضيات% 65
علم الحاسوب% 75
علم الحاسوب - مسار االمن السيرباين% 75
)علم الحاسوب (مرشوط
% كحد أدىن يف مساق مقدمة إىل 75 مرشوط بالحصول عىل معدل

## 5. conv_047 - Arabic diploma literary

- Topic: `diploma_programs`
- Conversation type: `diploma`
- Review score: 5
- Failed/review flags: topic_continuity_ok, score_applied_to_correct_program, answer_is_concise_enough
- Why it failed: topic_continuity_ok=no, score_applied_to_correct_program=no, answer_is_concise_enough=review
- Likely cause: Answer shape may be too long, too generic, or not student-friendly.
- Suggested fix type: answer formatting

### Exact Bad Assistant Turns

#### Turn 2

- User: شو الدبلومات؟
- Issue: possibly too long; source does not match expected topic
- Assistant: - 52027/2026 وس للفصل األول�التخصصات المطروحة لدرجة البكالوري
مكان الدراسةالكلية التخصصالحد األدىن
ملعدل
الثانوية
العامةفرع الثانوية
العامة
حــــرم أبوديسكلية العلوم
والتكنولوجياالعلوم الحياتية% 70
علمي، صناعي،
تكنولوجياالعلوم الحياتية (مرشوط)
% كحد أدىن مع 70 الحصول عىل معدل تراكمي ال يقل عنبرشط
العام الدرايس األول .نهاية %65
- % كحد أدىن مع 70 الحصول عىل معدل تراكمي ال يقل عنبرشط
العام الدرايس األول .نهاية %65
الرياضيات% 65
علم الحاسوب% 75
علم الحاسوب - مسار االمن السيرباين% 75
)علم الحاسوب (مرشوط
% كحد أدىن يف مساق مقدمة إىل 75 مرشوط بالحصول عىل معدل
- يتم قبول الطلبة (يف جميع التخصصات ما عدا الطب البرشي) وفقاً ملعدالتهم املئوية التي تم احتسابها حسب رشوط معادلة اوالً:
ووزارة الرتبية والتعليم العايل الفلسطينية.
- SAT -AP رشوط القبول لكلية الطب البرشي لحملة شهادةثانياً:
.1200 وهام الرياضيات والقراءة التحليلية بحيث يكون مجموع العالمة فيهام SAT1 .

#### Turn 5

- User: اسعاف وطوارئ؟
- Issue: possibly too long
- Assistant: - بنك فلسطين حساب رقم 585358
كلية المهن الصحية
العلاج الطبيعي (لطلبة البجروت) تحضيري
11
18
290
-
6035
0
بنك فلسطين حساب رقم 585358
كلية المهن الصحية
الاسعاف والطوارئ
9
13
285
-
4520
5
1425
بنك فلسطين حساب رقم 585358
كلية المهن الصحية
الاسعاف والطوارئ(لطلبة البجروت)تحضيري
9
18
290
-
- 250
18
5315
البنك العربي حساب رقم 300940
دبلوم فني الاسعاف والطوارئ
250
18
5315
البنك العربي حساب رقم 300940
دبلوم فنون التجميل و تقنياته
250
18
5315
البنك العربي حساب رقم 300940
دبلوم تصميم الديكور باستخدام الحاسوب
250
18
5315
البنك العربي حساب رقم 300940

## 6. conv_071 - Mixed English then Arabic scholarships

- Topic: `scholarships`
- Conversation type: `language_switch`
- Review score: 5
- Failed/review flags: topic_continuity_ok, answer_is_concise_enough, answer_is_student_friendly, hallucination_risk
- Why it failed: topic_continuity_ok=no, answer_is_concise_enough=review, answer_is_student_friendly=review, hallucination_risk=review
- Likely cause: Answer shape may be too long, too generic, or not student-friendly.
- Suggested fix type: answer formatting

### Exact Bad Assistant Turns

#### Turn 1

- User: Hi my name is Sara
- Issue: possibly too long
- Assistant: - Abu Dis
Faculty of Engineering
The Equivalent track, in all disciplines:
Provided that an average of 85% or higher in the basic subjects in the Tawjihi certificate: mathematics, physics, and chemistry
75%
Scientific, Industrial, Information Technology
Abu Dis
- Faculty of Arts
- Arabic Language and Literature
- Social Work
- Chinese Language
- Tourist Guidance and Antiquities
- Maintenance and Restoration of Antiquities
%65
All Branches
Abu Dis
Faculty of Arts
Preparatory Year (Jerusalemites only)
Provided that a minimum cumulative GPA of 65% is obtained by the end of the first semester.
- %60
All Branches
Abu Dis
Faculty of Arts
English Language and Literature
%70
All Branches
Hind Al-Husseini
Faculty of Arts
- Arabic Language and Literature
- English Language and Literature
%60
All Branches
Abu Dis
Faculty of Arts
- Fine Arts
- Physical Education
%65
All Branches
Abu Dis /
Jerusalem (Burj Al Luqluq)
Faculty of Arts
Physical Education
%60
All Branches
Abu Dis
Faculty of Business and Economics
- Accounting & Banking Finance
- Marketing
- Business Administration
- Economics
Note: Admission to the above majors is after the completion of the first academic year (two semesters) and the fulfillment of the conditions of specialization, meaning that the student's specialization in the first academic year is (general).
- Bachelor's Degree Programs Offered - Al-Quds University
BACHELOR'S DEGREE PROGRAMS OFFERED
Bachelor's Degree Programs Offered
Bachelor’s Degree Programs Offered for the First Semester 2025/2026
Place of Study
Faculty
Specialization
Minimum High School Average
High School Stream (Tawjihi)
Abu Dis
College of Da'wah and Fundamentals of Religion
- Da’wa & Fund.

#### Turn 3

- User: what can I study
- Issue: possibly generic or too short
- Assistant: I can help with that. Do you want bachelor's options or diploma options?

#### Turn 5

- User: احكيلي بالعربي عن المنح
- Issue: high-confidence factual answer without sources
- Assistant: سأستمر بالإجابة بالعربية ما لم تغيّر اللغة.

## 7. conv_036 - Arabic broad Tawjihi programs

- Topic: `what_can_i_study`
- Conversation type: `score_first_more`
- Review score: 4
- Failed/review flags: profile_memory_ok, answer_is_concise_enough, answer_is_student_friendly
- Why it failed: profile_memory_ok=no, answer_is_concise_enough=review, answer_is_student_friendly=review
- Likely cause: Student facts may not be extracted or retained correctly.
- Suggested fix type: profile extraction

### Exact Bad Assistant Turns

#### Turn 1

- User: مرحبا انا محمد
- Issue: possibly too long; source does not match expected topic
- Assistant: - مديرة التسجيل
جهاد عبد اللطيف سيد
مسجل
حسن انور القاضي
رئيس قسم الارشيف
ديانا وصفي عريقات
مسجل
كفاح يوسف ربيع
مسجل
لينا محمد الخطيب
مسجل
محمد صلاح الدين درويش
موظف ارشيف
مروان موسى شحادة
مسجل
مها عزالدين الدجاني
مسجل حرم هند الحسيني
هناء حسن عبد الرحمن
- عىل الربنامــج الــكرتوين الخــاص بالدائــرة والــذي تــم تطويــره
مــن قبــل مركــز تكنولوجيــا املعلومــات يف الجامعــة بحيــث
يعتمــد عىل بنــك املعلومــات املتوفــرة مــن املســح االجتامعي
االلــكرتوين حيــث يقــوم الــطالب بتعبئــة وتحديــث بياناتهــم
االجتامعيــة واالقتصاديــة مــن البورتــال الخــاص بهــم.
- منحة المهندس محمد الخطيب
منحة صندوق التضامن الاسلامي
منحة الاتصالات الفلسطينية
منحة اصدقاء كلية الطب – جامعة القدس
منحة مؤسسة التضامن الفلسطينية السويدية
منحة مؤسسة الجراحي
منحة شركة القدس للصناعات الكيماوية
منحة عائلة المرحوم محمد احمد زاهر
- منحة شركة القدس للصناعات الكيماوية
منحة عائلة المرحوم محمد احمد زاهر
منحة جريدة القدس
منحة الجمعية الخيرية المتحدة للأراضي المقدسة
منحة لجنة زكاة القدس
منحة مؤسسة هاني القدومي للمنح الدراسية المحدودة
منحة الدكتور محمد سعيد النابلسي

#### Turn 2

- User: جبت 85 بالتوجيهي ومن الفرع العلمي شو بقدر ادرس
- Issue: possibly generic or too short
- Assistant: أستطيع مساعدتك بذلك. هل تريد خيارات البكالوريوس أم خيارات الدبلوم؟

## 8. conv_039 - Arabic علم حاسوب

- Topic: `computer_science`
- Conversation type: `program_first`
- Review score: 4
- Failed/review flags: topic_continuity_ok, score_applied_to_correct_program
- Why it failed: topic_continuity_ok=no, score_applied_to_correct_program=no
- Likely cause: Needs manual inspection.
- Suggested fix type: topic memory

### Exact Bad Assistant Turns

#### Turn 5

- User: اعطيني المصدر
- Issue: scenario-level flags need human review
- Assistant: هذه مصادر الإجابة السابقة:
- رسالة الكلية:
- الموظفين
- برامج البكالوريوس المطروحة للفصل الدراسي الثاني 2026/2025

## 9. conv_072 - Mixed Arabic then English CS

- Topic: `computer_science`
- Conversation type: `language_switch`
- Review score: 4
- Failed/review flags: profile_memory_ok, source_category_correct, answer_is_concise_enough
- Why it failed: profile_memory_ok=no, source_category_correct=review, answer_is_concise_enough=review
- Likely cause: Retrieved or cited sources may not match the student topic.
- Suggested fix type: retrieval routing / source filtering

### Exact Bad Assistant Turns

#### Turn 1

- User: مرحبا انا ليث
- Issue: possibly too long; source does not match expected topic
- Assistant: - عىل الربنامــج الــكرتوين الخــاص بالدائــرة والــذي تــم تطويــره
مــن قبــل مركــز تكنولوجيــا املعلومــات يف الجامعــة بحيــث
يعتمــد عىل بنــك املعلومــات املتوفــرة مــن املســح االجتامعي
االلــكرتوين حيــث يقــوم الــطالب بتعبئــة وتحديــث بياناتهــم
االجتامعيــة واالقتصاديــة مــن البورتــال الخــاص بهــم.
- يسمح للطالب التقدم لامتحان إعادة في حال الرسوب في مساق واحد فقط بحيث تعتمد علامة امتحان الإعادة.
- (اي التقدم لامتحان اعادة وترصد علاماته النهائية في المساق من امتحان الاعادة فقط يتم اعتماد علامة امتحان الاعادة)
يتم الاعلان عن مواعيد امتحانات الاعادة المذكورة في البنود (a) و (b) من هذه الماده في وقت قريب من مواعيد الامتحانات النهائية.
- 1
نــــشــــرة االلــتــــحـــاق
بجــامــعـــة الـــقــــدس
2027 - 2026
دليـــــل االلتـــحــــــــاق
شيكل 220 مالحظة: تعبئة البيانات في الطلب المجاني تعفيك من شراء رزمة االلتحاق والبالغة
طـلـب االلتـــحاق المجاني
0528885734 0528885733 022756200 :مركز االتصال   SMS سيتم إرسال رقم الطلب وكلمة المرور من خالل رسالة قصيرة
إلى الهاتف المحمول خالل أسبوع من تعبئة الطلب.

#### Turn 5

- User: tell me in arabic
- Issue: possibly too long; noisy or unrelated source appears
- Assistant: - Faculty of Engineering:
Dual Studies Programs
Conditional admission for matriculation students:
Electrical Engineering, Industrial Engineering
%75
Scientific, Industrial, Information Technology
Abu Dis
Faculty of Law
Law
%75
Scientific, Arts, Sharia
Beit Hanina
Faculty of Law
Law/ Sub-Law of Israel
%75
Scientific, Arts, Sharia
Abu Dis
Faculty of Educational Sciences
- Psychology
- Primary Education
- Kindergarten
- Special Education
Note: Admission to the above majors will be after the completion of the first academic year (two semesters) and the fulfillment of the conditions of specialization, meaning that the student's specialization in the first academic year is (general).
- %65
All Branches
Abu Dis
Faculty of Educational Sciences
Preparatory Year (Jerusalemites only)
Provided that a minimum cumulative GPA of 65% is obtained by the end of the first semester.
- %60
All Branches
Abu Dis
Faculty of Arts
- Arabic Language and Literature
- Faculty of Science & Technology
Applied & Industrial Technology
Pharmaceutical Technology
Abu Dis
Faculty of Science & Technology
Applied & Industrial Technology
Detergents Cosmetics & Application
Abu Dis
Faculty of Science & Technology
Physics
-
Abu Dis
Faculty of Science & Technology
Mathematics
-
Abu Dis
Faculty of Science & Technology
Water Science Innovations
-
Abu Dis
Faculty of Science & Technology
Renewable Energy & Sustainability
-
Abu Dis
Faculty of Engineering
Electronics & Computer Engineering
-
Abu Dis
Faculty of Arts
Digital Media & Communications
-
Ramallah
Faculty of Arts
Translation & Interpretation
-
Abu Dis
Faculty of Arts
Criminology
-
Abu Dis
Faculty of Arts
Arabic Language and Literature
-
Abu Dis
Faculty of Arts
Islamic Archaeology
-
Abu Dis
Faculty of Arts
Rehabitation & Preservation
-
Abu Dis
Faculty of Arts
Entrepreneurship In sport business
-
Abu Dis
Faculty of Arts
Social Work
-
Abu Dis
Faculty of Arts
Contemporary Islamic Studies

## 10. conv_088 - Mixed law

- Topic: `law`
- Conversation type: `specific_eligibility`
- Review score: 4
- Failed/review flags: score_applied_to_correct_program, language_switch_handled
- Why it failed: score_applied_to_correct_program=no, language_switch_handled=no
- Likely cause: Language detection or Arabic follow-up behavior may be weak.
- Suggested fix type: Arabic normalization

### Exact Bad Assistant Turns

#### Turn 5

- User: مختصر
- Issue: scenario-level flags need human review
- Assistant: - Accepted Certificates - Al-Quds University
- ACCEPTED CERTIFICATES
- Accepted Certificates
- In addition to the Palestinian High School Certificate “Tawjihi”, Al-Quds University accepts a range of Arab and international high school certificates, provided they meet the conditions for equivalency set by the Palestinian Ministry of Higher Education.

## 11. conv_044 - Arabic pharmacy

- Topic: `pharmacy`
- Conversation type: `specific_eligibility`
- Review score: 3
- Failed/review flags: score_applied_to_correct_program, source_category_correct
- Why it failed: score_applied_to_correct_program=no, source_category_correct=review
- Likely cause: Retrieved or cited sources may not match the student topic.
- Suggested fix type: retrieval routing / source filtering

### Exact Bad Assistant Turns

#### Turn 4

- User: وين الكلية؟
- Issue: noisy or unrelated source appears
- Assistant: - تطرح جامعة القدس أكثر من 55 برنامج بكالوريوس تغطي التخصصات العلمية الرئيسة وتخصصات العلوم الانسانية، ويقبل فيها سنويًا ما يزيد عن 2500 طالب وطالبة، وبالامكان التعرف عليها من خلال الصفحات الخاصة بكل كلية او من خلال دليل الالتحاق.
- برامج الدبلوم المطروحة للفصل الدراسي الثاني 2026/2025
تطرح كلية القدس المهنية 7 برامج دبلوم وهي برمجة تطبيقات الهواتف الذكية،تصميم وتطوير صفحات الويب، شبكات الحاسوب والانترنت، الإسعاف والطوارئ، فنون التجميل وتقنياته وتصفيف الشعر والعناية به وللتعرف عليها من خلال دليل الالتحاق او صفحة الكلية.

## 12. conv_060 - Arabic study abroad

- Topic: `study_abroad`
- Conversation type: `exchange`
- Review score: 3
- Failed/review flags: source_category_correct, answer_is_concise_enough
- Why it failed: source_category_correct=no, answer_is_concise_enough=review
- Likely cause: Retrieved or cited sources may not match the student topic.
- Suggested fix type: retrieval routing / source filtering

### Exact Bad Assistant Turns

#### Turn 1

- User: بدي ادرس برا
- Issue: source does not match expected topic
- Assistant: هذه خيارات البكالوريوس التي تبدو متوافقة مع المعلومات التي شاركتها:
- كلية العلوم والتكنولوجيا - علم الحاسوب علم الحاسوب/مسار الأمن السيبراني (الحد الأدنى 75%, العلمي, الصناعي, تكنولوجيا المعلومات)

#### Turn 2

- User: عن طريق الجامعة؟
- Issue: possibly too long; source does not match expected topic
- Assistant: - الدفع عن طريق البطاقة الالكترونية visa
تتوفر الامكانية بعد الدخول الى ملف الطلب الالكتروني, في رسالة القبول بجانب المبلغ المطلوب للدفع ستجدون اشارة تأخدكم الى شاشة الدفع باستخدام بطاقة الفيزا, اشعار الدفع يظهر لنا في نفس اليوم.
- التحويلات البنكية من البنوك الاخرى أو خارج فلسطين
يمكنك دفع الرسوم الجامعية من خلال تحويل قيمة الرسوم الجامعية بشكل مباشر من حسابك داخل البلاد او خارج البلاد الى حساب الجامعة في بنك فلسطين باستخدام المعلومات البنكية أدناه، على أن يتم تزويد دائرة القبول في الجامعة ببيانات الطالب (رقم طلب الالتحاق والاسم الرباعي) وبيانات الحوالة التي تظهر على الشاشة بعد إتمام العملية (رقم الحوالة والبنك الصادر منه والمبلغ وتاريخ الحركة) من خلال البريد الالكتروني
admissionhelp@alquds.edu
المعلومات البنكية لجامعة القدس في بنك فلسطين،
رقم البنك 89، رقم الفرع 470، رمز السويفت PALSPS22
- بنك الفلسطين – فرع ابو ديس
جامعة القدس – صندوق الطالب
حساب رقم 575858
المهام
تجنيد الدعم المالي للطلبة المحتاجين لتغطية أقساطهم الجامعية من ممولين محليين ودوليين
الإعلان لطلبة الجامعة عن توفير منح ومساعدات دراسية
دراسة أوضاع الطلبة بالتعاون مع وحدة المسح الاجتماعي التابعة لعمادة شؤون الطلبة
تجهيز قوائم بأسماء الطلبة المحتاجين ضمن مواصفات ومعايير معينة
توزيع المساعدات على الطلبة المحتاجين بناء على تقييم لجنة المسح الاجتماعي
- باســتخدام الربنامــج االلــكرتوين، وهــي طريقــة جديــدة
وتعتمــد 2019/2020 اتبعــت مــن بدايــة العــام األكادميــي
عىل الربنامــج الــكرتوين الخــاص بالدائــرة والــذي تــم تطويــره
مــن قبــل مركــز تكنولوجيــا املعلومــات يف الجامعــة بحيــث

#### Turn 3

- User: في فرص؟
- Issue: source does not match expected topic
- Assistant: - الشهادات المقبولة - Al-Quds University
الشهادات المقبولة
بالاضافة الى شهادة الثانوية العامة الفلسطينية، تقبل جامعة القدس مجموعة من الشهادات العربية والدولية التي تعادل الثانوية العامة، والتي تخضع لشروط المعادلة التي تحددها وزارة التربية و التعليم العالي الفلسطينية.
- بامكان الطلبة تعبئة طلبات الالتحاق قبل ظهور نتائج الثانوية العامة او ما يعادلها من الشهادات الاخرى، حيث ان التقدم المبكر بطلب الالتحاق يعزز من فرص القبول في البرنامج او التخصص المرغوب، على ان يتم تزويد دائرة القبول في الجامعة بالوثائق الرسمية لدى صدورها.
- الثانوية العامة الفلسطينية بكافة فروعها
تقبل جامعة القدس كافة فروع الثانوية العامة الفلسطينية وفقا لشروط القبول الخاصة
ببرامجها المختلفة
وفقا للأتي:
تحقيق الشروط التي تضعها الكلية او التخصص فيما يتعلق بالمعدل وفرع الثانوية، اضافة الى اجتياز امتحان القدرات ان وجد .
- على الطلبة الحاصلين على شهادة الثانوية العامة في الاعوام السابقة تزويد دائرة القبول (الحرم الرئيسي/أبوديس) بصورة مصدقة عن كشف علامات الثانوية العامة وذلك بعد تعبئة الطلب وذلك لمراسلة الكلية المعنية و التأكد من تحقيق شروط الالتحاق بالكلية/التخصص.

#### Turn 4

- User: كيف بقدم
- Issue: source does not match expected topic
- Assistant: - الجواب (قراءة التقويم الاكاديمي على صفحة الجامعه)
كيف يتم سحب المساق سحبا متاخرا ؟
- الجواب (يمكن للطالب مراجعة رئيس الدائرة لسحب المساق عبر شاشة السحب المتاخر )
لقد داومت في مساق منذ بداية الفصل ولكن غير مثبت في برنامجي او لا يظهر اسمي لدى المدرس ماذا افعل؟

#### Turn 5

- User: المصدر
- Issue: source does not match expected topic
- Assistant: هذه مصادر الإجابة السابقة:
- كيف يتم سحب المساق سحبا متاخرا ؟
- الشهادات المقبولة

## 13. conv_073 - Mixed name memory Arabic question

- Topic: `memory`
- Conversation type: `memory_check`
- Review score: 3
- Failed/review flags: source_category_correct, answer_is_concise_enough, answer_is_student_friendly
- Why it failed: source_category_correct=review, answer_is_concise_enough=review, answer_is_student_friendly=review
- Likely cause: Retrieved or cited sources may not match the student topic.
- Suggested fix type: retrieval routing / source filtering

### Exact Bad Assistant Turns

#### Turn 1

- User: my name is Lina
- Issue: possibly too long
- Assistant: - Abu Dis
Faculty of Engineering
The Equivalent track, in all disciplines:
Provided that an average of 85% or higher in the basic subjects in the Tawjihi certificate: mathematics, physics, and chemistry
75%
Scientific, Industrial, Information Technology
Abu Dis
- Faculty of Engineering:
Dual Studies Programs
Conditional admission for matriculation students:
Electrical Engineering, Industrial Engineering
%75
Scientific, Industrial, Information Technology
Abu Dis
Faculty of Law
Law
%75
Scientific, Arts, Sharia
Beit Hanina
Faculty of Law
Law/ Sub-Law of Israel
%75
Scientific, Arts, Sharia
Abu Dis
Faculty of Educational Sciences
- Psychology
- Primary Education
- Kindergarten
- Special Education
Note: Admission to the above majors will be after the completion of the first academic year (two semesters) and the fulfillment of the conditions of specialization, meaning that the student's specialization in the first academic year is (general).
- %65
All Branches
Abu Dis
Faculty of Educational Sciences
Preparatory Year (Jerusalemites only)
Provided that a minimum cumulative GPA of 65% is obtained by the end of the first semester.
- %60
All Branches
Abu Dis
Faculty of Arts
- Arabic Language and Literature

#### Turn 2

- User: remember it
- Issue: possibly too long; noisy or unrelated source appears
- Assistant: - Abu Dis
Al-Quds Bard College of Arts and Sciences
Humanities:
- Literature and Society
- Digital Media and Communication
%72
All Branches
Abu Dis
Faculty of Medicine
The regular track for Tawjihi students
%96.5
Scientific
Abu Dis
Faculty of Medicine
Parallel Track for Tawjihi Students
%94
Scientific
Abu Dis
Faculty of Medicine
The regular track for ‘Bagrut’ students
%93
Scientific
Abu Dis
Faculty of Medicine
Preparatory Track for ‘Bagrut’ Students
%80
Scientific
Abu Dis
Faculty of Dentistry
Regular Track
%90
Scientific
Abu Dis
Faculty of Dentistry
Parallel Track
%85
Scientific
Abu Dis
Faculty of Dentistry
Equivalent track (students need to have an average of 85% or higher in the basic subjects of the Tawjihi certificate: mathematics, physics, chemistry, and biology)
%80
Scientific
Abu Dis
Faculty of Dentistry
Preparatory Track for ‘Bagrut’ Students
%80
Scientific
Abu Dis
Faculty of Pharmacy
Regular Track
%80
Scientific
Abu Dis
Faculty of Pharmacy
- Faculty of Engineering:
Dual Studies Programs
Conditional admission for matriculation students:
Electrical Engineering, Industrial Engineering
%75
Scientific, Industrial, Information Technology
Abu Dis
Faculty of Law
Law
%75
Scientific, Arts, Sharia
Beit Hanina
Faculty of Law
Law/ Sub-Law of Israel
%75
Scientific, Arts, Sharia
Abu Dis
Faculty of Educational Sciences
- Psychology
- Primary Education
- Kindergarten
- Special Education
Note: Admission to the above majors will be after the completion of the first academic year (two semesters) and the fulfillment of the conditions of specialization, meaning that the student's specialization in the first academic year is (general).
- %65
All Branches
Abu Dis
Faculty of Educational Sciences
Preparatory Year (Jerusalemites only)
Provided that a minimum cumulative GPA of 65% is obtained by the end of the first semester.
- %60
All Branches
Abu Dis
Faculty of Arts
- Arabic Language and Literature

#### Turn 4

- User: what can I study
- Issue: possibly generic or too short
- Assistant: I can help with that. Do you want bachelor's options or diploma options?

#### Turn 5

- User: شو اسمي؟
- Issue: possibly generic or too short
- Assistant: اسمك Lina.

## 14. conv_100 - Mixed chaotic real student chat

- Topic: `multi_topic`
- Conversation type: `chaotic_topic_switch`
- Review score: 3
- Failed/review flags: profile_memory_ok, answer_is_concise_enough
- Why it failed: profile_memory_ok=no, answer_is_concise_enough=review
- Likely cause: Student facts may not be extracted or retained correctly.
- Suggested fix type: profile extraction

### Exact Bad Assistant Turns

#### Turn 1

- User: hi im khaled
- Issue: possibly too long
- Assistant: - Bachelor's Degree Programs Offered - Al-Quds University
BACHELOR'S DEGREE PROGRAMS OFFERED
Bachelor's Degree Programs Offered
Bachelor’s Degree Programs Offered for the First Semester 2025/2026
Place of Study
Faculty
Specialization
Minimum High School Average
High School Stream (Tawjihi)
Abu Dis
College of Da'wah and Fundamentals of Religion
- Da’wa & Fund.
- Of Religion
- Jurisprudence and Legislation
%65
All Branches
Abu Dis
College of Da'wah and Fundamentals of Religion
- Islamic Economics and Finance
%70
All Branches
Abu Dis
College of Quran and Islamic Studies
- Quran and Islamic Studies
%65
All Branches
Abu Dis
College of Da'wah and Fundamentals of Religion
- Preparatory Year (Jerusalemites only)
%60
All Branches
Abu Dis
Al-Quds Bard College of Arts and Sciences
- Computer Science (Mobilized)
Provided the student scores a minimum average of 75% in the ‘Introduction to Computer Science’ course and the ‘Fundamentals of Programming’ course.
- %70
Scientific, Industrial, Information Technology
Abu Dis
College of Science and Technology
Professional in sustainable agriculture
%65
Scientific, Industrial, Information Technology
Abu Dis
College of Science and Technology
Professional in Cosmetic Sciences
%70
Scientific, Industrial, Information Technology
Hind Al-Husseini
College of Science and Technology
Professional in Cosmetic Sciences
60%
Scientific, Industrial, Information Technology
Abu Dis
College of Science and Technology
Preparatory Year (Jerusalemites only)
Provided that a minimum cumulative GPA of 65% is obtained by the end of the first semester.

## 15. conv_013 - English law literary student

- Topic: `law`
- Conversation type: `specific_eligibility`
- Review score: 2
- Failed/review flags: source_category_correct, answer_is_concise_enough
- Why it failed: source_category_correct=review, answer_is_concise_enough=review
- Likely cause: Retrieved or cited sources may not match the student topic.
- Suggested fix type: retrieval routing / source filtering

### Exact Bad Assistant Turns

#### Turn 5

- User: what papers do i need
- Issue: possibly too long; noisy or unrelated source appears
- Assistant: - -
Methods of Teaching Mathematics
Abu Dis, Dora
Educational Science
-
Methods of Teaching Social Sciences
Abu Dis, Dora
Educational Science
-
Methods of Teaching Special Needs
Abu Dis, Dora
Educational Science
-
Methods of Teaching Elementary Edu.
- & Kindergarten
Abu Dis, Dora
Educational Science
-
Methods of Teaching Arabic Language
Abu Dis, Dora
Educational Science
-
General Methods of Teaching
Abu Dis, Dora
Educational Science
-
Methods of Teaching English Language
Abu Dis, Dora
Educational Science
-
Early Childhood Education
Abu Dis, Dora, Hind
Educational Science
Special Education
-
Abu Dis, Dora
Educational Science
Educational Administration
-
Abu Dis, Dora
Educational Science
Edu.
- Of Religion
Jurisprudence & legislation
-
Abu Dis, Dora
Da'wa & Fund.
- Of Religion
Fundementals of Religions
Interpretation
Abu Dis
Faculty of Law
Law
Public Law
Abu Dis, Dora, Ramallah

## 16. conv_017 - English required documents

- Topic: `required_documents`
- Conversation type: `documents`
- Review score: 2
- Failed/review flags: source_category_correct, answer_is_concise_enough
- Why it failed: source_category_correct=review, answer_is_concise_enough=review
- Likely cause: Retrieved or cited sources may not match the student topic.
- Suggested fix type: retrieval routing / source filtering

### Exact Bad Assistant Turns

#### Turn 3

- User: do i need transcript
- Issue: possibly too long; noisy or unrelated source appears
- Assistant: - -
Methods of Teaching Mathematics
Abu Dis, Dora
Educational Science
-
Methods of Teaching Social Sciences
Abu Dis, Dora
Educational Science
-
Methods of Teaching Special Needs
Abu Dis, Dora
Educational Science
-
Methods of Teaching Elementary Edu.
- & Kindergarten
Abu Dis, Dora
Educational Science
-
Methods of Teaching Arabic Language
Abu Dis, Dora
Educational Science
-
General Methods of Teaching
Abu Dis, Dora
Educational Science
-
Methods of Teaching English Language
Abu Dis, Dora
Educational Science
-
Early Childhood Education
Abu Dis, Dora, Hind
Educational Science
Special Education
-
Abu Dis, Dora
Educational Science
Educational Administration
-
Abu Dis, Dora
Educational Science
Edu.
- Of Religion
Jurisprudence & legislation
-
Abu Dis, Dora
Da'wa & Fund.
- Of Religion
Fundementals of Religions
Interpretation
Abu Dis
Faculty of Law
Law
Public Law
Abu Dis, Dora, Ramallah

## 17. conv_021 - English fees question

- Topic: `fees`
- Conversation type: `fees`
- Review score: 2
- Failed/review flags: source_category_correct, answer_is_concise_enough
- Why it failed: source_category_correct=review, answer_is_concise_enough=review
- Likely cause: Retrieved or cited sources may not match the student topic.
- Suggested fix type: retrieval routing / source filtering

### Exact Bad Assistant Turns

#### Turn 3

- User: can i pay online
- Issue: source does not match expected topic
- Assistant: - The applicant must be a full-time student at AQU.
- Commitment to the instructions and rules stipulated in the contract between the students and the housing administration.
- Payment system:
The university uses a prepayment system, whereby a five-month payment is paid in advance, equivalent to one semester, and the contract and payment are counted from the day of boarding.
- The five-month advance payment for the two-room flat is equal to 3500 NIS.

#### Turn 4

- User: where is bank payment
- Issue: possibly too long; noisy or unrelated source appears
- Assistant: - Faculty of Arts
- Arabic Language and Literature
- Social Work
- Chinese Language
- Tourist Guidance and Antiquities
- Maintenance and Restoration of Antiquities
%65
All Branches
Abu Dis
Faculty of Arts
Preparatory Year (Jerusalemites only)
Provided that a minimum cumulative GPA of 65% is obtained by the end of the first semester.
- %60
All Branches
Abu Dis
Faculty of Arts
English Language and Literature
%70
All Branches
Hind Al-Husseini
Faculty of Arts
- Arabic Language and Literature
- English Language and Literature
%60
All Branches
Abu Dis
Faculty of Arts
- Fine Arts
- Physical Education
%65
All Branches
Abu Dis /
Jerusalem (Burj Al Luqluq)
Faculty of Arts
Physical Education
%60
All Branches
Abu Dis
Faculty of Business and Economics
- Accounting & Banking Finance
- Marketing
- Business Administration
- Economics
Note: Admission to the above majors is after the completion of the first academic year (two semesters) and the fulfillment of the conditions of specialization, meaning that the student's specialization in the first academic year is (general).
- The five-month advance payment for the two-room flat is equal to 3500 NIS.
- The five-month advance payment for the triple room flat is 2750 NIS.

#### Turn 5

- User: source
- Issue: noisy or unrelated source appears
- Assistant: Here are the sources from my previous answer:
- Conditional admission for matriculation students:
- The duties and responsibilities of the students at the dormitory:
- Master's Offered Programs - Al-Quds University

## 18. conv_022 - English academic calendar

- Topic: `academic_calendar`
- Conversation type: `calendar`
- Review score: 2
- Failed/review flags: source_category_correct, answer_is_concise_enough
- Why it failed: source_category_correct=review, answer_is_concise_enough=review
- Likely cause: Retrieved or cited sources may not match the student topic.
- Suggested fix type: retrieval routing / source filtering

### Exact Bad Assistant Turns

#### Turn 1

- User: when is semester start
- Issue: possibly too long
- Assistant: - Faculty of Engineering:
Dual Studies Programs
Conditional admission for matriculation students:
Electrical Engineering, Industrial Engineering
%75
Scientific, Industrial, Information Technology
Abu Dis
Faculty of Law
Law
%75
Scientific, Arts, Sharia
Beit Hanina
Faculty of Law
Law/ Sub-Law of Israel
%75
Scientific, Arts, Sharia
Abu Dis
Faculty of Educational Sciences
- Psychology
- Primary Education
- Kindergarten
- Special Education
Note: Admission to the above majors will be after the completion of the first academic year (two semesters) and the fulfillment of the conditions of specialization, meaning that the student's specialization in the first academic year is (general).
- %65
All Branches
Abu Dis
Faculty of Educational Sciences
Preparatory Year (Jerusalemites only)
Provided that a minimum cumulative GPA of 65% is obtained by the end of the first semester.
- %60
All Branches
Abu Dis
Faculty of Arts
- Arabic Language and Literature
- Bachelor's Degree Programs Offered - Al-Quds University
BACHELOR'S DEGREE PROGRAMS OFFERED
Bachelor's Degree Programs Offered
Bachelor’s Degree Programs Offered for the First Semester 2025/2026
Place of Study
Faculty
Specialization
Minimum High School Average
High School Stream (Tawjihi)
Abu Dis
College of Da'wah and Fundamentals of Religion
- Da’wa & Fund.

#### Turn 2

- User: academic calendar?
- Issue: possibly too long; noisy or unrelated source appears
- Assistant: - Academic calendar - Al-Quds University
ACADEMIC CALENDAR
Academic calendar
See academic calendar dates
- Faculty of Engineering:
Dual Studies Programs
Conditional admission for matriculation students:
Electrical Engineering, Industrial Engineering
%75
Scientific, Industrial, Information Technology
Abu Dis
Faculty of Law
Law
%75
Scientific, Arts, Sharia
Beit Hanina
Faculty of Law
Law/ Sub-Law of Israel
%75
Scientific, Arts, Sharia
Abu Dis
Faculty of Educational Sciences
- Psychology
- Primary Education
- Kindergarten
- Special Education
Note: Admission to the above majors will be after the completion of the first academic year (two semesters) and the fulfillment of the conditions of specialization, meaning that the student's specialization in the first academic year is (general).
- Master's Offered Programs - Al-Quds University
MASTER’S PROGRAMS OFFERED FOR THE FIRST SEMESTER OF THE 2025/2026 ACADEMIC YEAR
Master’s Programs Offered for the First Semester of the 2025/2026 Academic Year
Al-Quds University offers more than 45 master’s programs.
- European Studies
Abu Dis
LATEST NEWS
Latest News
AL-QUDS BARD GRADUATES OF MOLECULAR GENETICS PROGRAM ARE ELIGIBLE FOR MEDICAL LABORATORY PROFESSION LICENSING EXAM – JERUSALEM
Al-Quds Bard Graduates of Molecular Genetics Program are eligible for Medical Laboratory Profession Licensing Exam – Jerusalem
31 May at 2:46 pm
AL-QUDS UNIVERSITY CELEBRATES WINNERS OF THE SCIENTIFIC RESEARCH AWARDS FOR THE 2024–2025 ACADEMIC YEAR
Al-Quds University Celebrates Winners of the Scientific Research Awards for the 2024–2025 Academic Year
24 May at 10:44 am
KASTAMONU UNIVERSITY ERASMUS+ KA171 STUDENT MOBILITY FOR STUDIES CALL
18 May at 10:16 am
AL-QUDS UNIVERSITY HOLDS THE EIGHTH UNDERGRADUATE RESEARCH CONFERENCE WITH CROSS-BORDER NATIONAL AND REGIONAL PARTICIPATION
Al-Quds University Holds the Eighth Undergraduate Research Conference with Cross-Border National and Regional Participation
12 May at 10:46 am

#### Turn 3

- User: is it official
- Issue: possibly too long; noisy or unrelated source appears
- Assistant: - Faculty of Engineering:
Dual Studies Programs
Conditional admission for matriculation students:
Electrical Engineering, Industrial Engineering
%75
Scientific, Industrial, Information Technology
Abu Dis
Faculty of Law
Law
%75
Scientific, Arts, Sharia
Beit Hanina
Faculty of Law
Law/ Sub-Law of Israel
%75
Scientific, Arts, Sharia
Abu Dis
Faculty of Educational Sciences
- Psychology
- Primary Education
- Kindergarten
- Special Education
Note: Admission to the above majors will be after the completion of the first academic year (two semesters) and the fulfillment of the conditions of specialization, meaning that the student's specialization in the first academic year is (general).
- %65
All Branches
Abu Dis
Faculty of Educational Sciences
Preparatory Year (Jerusalemites only)
Provided that a minimum cumulative GPA of 65% is obtained by the end of the first semester.
- %60
All Branches
Abu Dis
Faculty of Arts
- Arabic Language and Literature
- Accepted Certificates - Al-Quds University
ACCEPTED CERTIFICATES
Accepted Certificates
In addition to the Palestinian High School Certificate “Tawjihi”, Al-Quds University accepts a range of Arab and international high school certificates, provided they meet the conditions for equivalency set by the Palestinian Ministry of Higher Education.

#### Turn 4

- User: send source
- Issue: noisy or unrelated source appears
- Assistant: Here are the sources from my previous answer:
- Conditional admission for matriculation students:
- ACCEPTED CERTIFICATES
- Master's Offered Programs - Al-Quds University

#### Turn 5

- User: what about registration date
- Issue: possibly too long; noisy or unrelated source appears
- Assistant: - القبول والتسجيل
مبنى الشهيد ياسر عرفات للانشطة الطلابية – الطابق الارضي
الحرم الرئيسي جامعة القدس
أبو ديس، فلسطين
هاتف:
0097022756200
بريد:
registration@alquds.edu
تواصل معنا عبر صفحات التواصل الاجتماعي
Facebook
Twitter
Instagram
YouTube
LinkedIn
- اضغط هنا
)
برامج البكالوريوس – (
اضغط هنا
)
برامج الماجستير – (
اضغط هنا
)
برامج الدكتوراه – (
اضغط هنا
)
كما يمكن التعرف على المزيد من التفاصيل عن التخصصات وشروط القبول من خلال مراجعة دليل الالتحاق:
https://www.alquds.edu/ar/admissions-registration-ar/admissions-ar/#guides
- كما يمكن التعرف على المزيد من التفاصيل عن التخصصات وشروط القبول من خلال مراجعة دليل الالتحاق:
https://www.alquds.edu/ar/admissions-registration-ar/admissions-ar/#guides
تنويه هام
: تم التوقف عن استقبال طلبات الالتحاق في كل من:
- تعلن لكم جامعة القدس عن توفير طلبات التحاق مجانية لدرجتي الدبلوم والبكالوريوس حتى تاريخ 30/07/2025، لطلبة الثانوية العامة (توجيهي، بجروت، IB، GCE، CLEP، أبيتور) للعام (2025)، حيث بإمكان الطلبة التقدم بطلب الالتحاق من الآن، ويمكن الحصول على الطلب المجاني بعد تعبئة نموذج خاص من خلال الرابط التالي:
https://www.alquds.edu/ar/admissions-registration-ar/admissions-ar/free-enrollment-application-ar/
التقدم المبكر للالتحاق بالجامعة يعزز فرصتك في الحصول على القبول
سيتم ارسال رقم الطلب وكلمة المرور من خلال رسالة قصيرة
sms

## 19. conv_027 - English study abroad and exchange

- Topic: `study_abroad`
- Conversation type: `exchange`
- Review score: 2
- Failed/review flags: source_category_correct, answer_is_concise_enough
- Why it failed: source_category_correct=review, answer_is_concise_enough=review
- Likely cause: Retrieved or cited sources may not match the student topic.
- Suggested fix type: retrieval routing / source filtering

### Exact Bad Assistant Turns

#### Turn 1

- User: can i study abroad
- Issue: possibly too long; noisy or unrelated source appears
- Assistant: - Bachelor's Degree Programs Offered - Al-Quds University
BACHELOR'S DEGREE PROGRAMS OFFERED
Bachelor's Degree Programs Offered
Bachelor’s Degree Programs Offered for the First Semester 2025/2026
Place of Study
Faculty
Specialization
Minimum High School Average
High School Stream (Tawjihi)
Abu Dis
College of Da'wah and Fundamentals of Religion
- Da’wa & Fund.
- Of Religion
- Jurisprudence and Legislation
%65
All Branches
Abu Dis
College of Da'wah and Fundamentals of Religion
- Islamic Economics and Finance
%70
All Branches
Abu Dis
College of Quran and Islamic Studies
- Quran and Islamic Studies
%65
All Branches
Abu Dis
College of Da'wah and Fundamentals of Religion
- Preparatory Year (Jerusalemites only)
%60
All Branches
Abu Dis
Al-Quds Bard College of Arts and Sciences
- Student Exchange Program with Budapest Metropolitan University (METU) in Hungary - Al-Quds University
Announcement
Study Abroad Opportunities
STUDENT EXCHANGE PROGRAM WITH BUDAPEST METROPOLITAN UNIVERSITY (METU) IN HUNGARY
Student Exchange Program with Budapest Metropolitan University (METU) in Hungary
Published on
5 Apr at 1:55 pm
Updated on
5 Apr at 1:55 pm
- KASTAMONU UNIVERSITY ERASMUS+ KA171 STUDENT MOBILITY FOR STUDIES CALL - Al-Quds University
Announcement
Study Abroad Opportunities
KASTAMONU UNIVERSITY ERASMUS+ KA171 STUDENT MOBILITY FOR STUDIES CALL
Published on
18 May at 10:16 am
Updated on
31 May at 10:27 am

#### Turn 2

- User: exchange programs?
- Issue: possibly too long; noisy or unrelated source appears; source does not match expected topic
- Assistant: - Bachelor's Degree Programs Offered - Al-Quds University
BACHELOR'S DEGREE PROGRAMS OFFERED
Bachelor's Degree Programs Offered
Bachelor’s Degree Programs Offered for the First Semester 2025/2026
Place of Study
Faculty
Specialization
Minimum High School Average
High School Stream (Tawjihi)
Abu Dis
College of Da'wah and Fundamentals of Religion
- Da’wa & Fund.
- Of Religion
- Jurisprudence and Legislation
%65
All Branches
Abu Dis
College of Da'wah and Fundamentals of Religion
- Islamic Economics and Finance
%70
All Branches
Abu Dis
College of Quran and Islamic Studies
- Quran and Islamic Studies
%65
All Branches
Abu Dis
College of Da'wah and Fundamentals of Religion
- Preparatory Year (Jerusalemites only)
%60
All Branches
Abu Dis
Al-Quds Bard College of Arts and Sciences
- Master's Offered Programs - Al-Quds University
MASTER’S PROGRAMS OFFERED FOR THE FIRST SEMESTER OF THE 2025/2026 ACADEMIC YEAR
Master’s Programs Offered for the First Semester of the 2025/2026 Academic Year
Al-Quds University offers more than 45 master’s programs.

#### Turn 3

- User: how to apply for exchange
- Issue: source does not match expected topic
- Assistant: - In accordance with the admission requirements for its various programs, Al-Quds University accepts all streams of the Palestinian High School Certificate “Tawjihi”.
- Students must meet the conditions set by the desired college or specialization regarding the average and high school branch.
- Students who obtained a high school diploma one or more years before applying to AQU must provide the Admissions Department (Main Campus/Abu Dis) with a certified copy of their high school transcript after filling out the application.
- This allows the department to correspond with the relevant college and ensure that the conditions for joining are met.

#### Turn 4

- User: is it for undergrad
- Issue: possibly too long; noisy or unrelated source appears; source does not match expected topic
- Assistant: - European Studies
Abu Dis
LATEST NEWS
Latest News
AL-QUDS BARD GRADUATES OF MOLECULAR GENETICS PROGRAM ARE ELIGIBLE FOR MEDICAL LABORATORY PROFESSION LICENSING EXAM – JERUSALEM
Al-Quds Bard Graduates of Molecular Genetics Program are eligible for Medical Laboratory Profession Licensing Exam – Jerusalem
31 May at 2:46 pm
AL-QUDS UNIVERSITY CELEBRATES WINNERS OF THE SCIENTIFIC RESEARCH AWARDS FOR THE 2024–2025 ACADEMIC YEAR
Al-Quds University Celebrates Winners of the Scientific Research Awards for the 2024–2025 Academic Year
24 May at 10:44 am
KASTAMONU UNIVERSITY ERASMUS+ KA171 STUDENT MOBILITY FOR STUDIES CALL
18 May at 10:16 am
AL-QUDS UNIVERSITY HOLDS THE EIGHTH UNDERGRADUATE RESEARCH CONFERENCE WITH CROSS-BORDER NATIONAL AND REGIONAL PARTICIPATION
Al-Quds University Holds the Eighth Undergraduate Research Conference with Cross-Border National and Regional Participation
12 May at 10:46 am
- Faculty of Engineering:
Dual Studies Programs
Conditional admission for matriculation students:
Electrical Engineering, Industrial Engineering
%75
Scientific, Industrial, Information Technology
Abu Dis
Faculty of Law
Law
%75
Scientific, Arts, Sharia
Beit Hanina
Faculty of Law
Law/ Sub-Law of Israel
%75
Scientific, Arts, Sharia
Abu Dis
Faculty of Educational Sciences
- Psychology
- Primary Education
- Kindergarten
- Special Education
Note: Admission to the above majors will be after the completion of the first academic year (two semesters) and the fulfillment of the conditions of specialization, meaning that the student's specialization in the first academic year is (general).
- %65
All Branches
Abu Dis
Faculty of Educational Sciences
Preparatory Year (Jerusalemites only)
Provided that a minimum cumulative GPA of 65% is obtained by the end of the first semester.
- %60
All Branches
Abu Dis
Faculty of Arts
- Arabic Language and Literature

#### Turn 5

- User: give me link
- Issue: noisy or unrelated source appears; source does not match expected topic
- Assistant: Here are the sources from my previous answer:
- LATEST NEWS
- Conditional admission for matriculation students:

## 20. conv_029 - English name memory

- Topic: `memory`
- Conversation type: `memory_check`
- Review score: 2
- Failed/review flags: answer_is_concise_enough, answer_is_student_friendly
- Why it failed: answer_is_concise_enough=review, answer_is_student_friendly=review
- Likely cause: Answer shape may be too long, too generic, or not student-friendly.
- Suggested fix type: answer formatting

### Exact Bad Assistant Turns

#### Turn 1

- User: hi my name is Omar
- Issue: possibly too long
- Assistant: - Abu Dis
Faculty of Engineering
The Equivalent track, in all disciplines:
Provided that an average of 85% or higher in the basic subjects in the Tawjihi certificate: mathematics, physics, and chemistry
75%
Scientific, Industrial, Information Technology
Abu Dis
- Faculty of Arts
- Arabic Language and Literature
- Social Work
- Chinese Language
- Tourist Guidance and Antiquities
- Maintenance and Restoration of Antiquities
%65
All Branches
Abu Dis
Faculty of Arts
Preparatory Year (Jerusalemites only)
Provided that a minimum cumulative GPA of 65% is obtained by the end of the first semester.
- %60
All Branches
Abu Dis
Faculty of Arts
English Language and Literature
%70
All Branches
Hind Al-Husseini
Faculty of Arts
- Arabic Language and Literature
- English Language and Literature
%60
All Branches
Abu Dis
Faculty of Arts
- Fine Arts
- Physical Education
%65
All Branches
Abu Dis /
Jerusalem (Burj Al Luqluq)
Faculty of Arts
Physical Education
%60
All Branches
Abu Dis
Faculty of Business and Economics
- Accounting & Banking Finance
- Marketing
- Business Administration
- Economics
Note: Admission to the above majors is after the completion of the first academic year (two semesters) and the fulfillment of the conditions of specialization, meaning that the student's specialization in the first academic year is (general).
- Bachelor's Degree Programs Offered - Al-Quds University
BACHELOR'S DEGREE PROGRAMS OFFERED
Bachelor's Degree Programs Offered
Bachelor’s Degree Programs Offered for the First Semester 2025/2026
Place of Study
Faculty
Specialization
Minimum High School Average
High School Stream (Tawjihi)
Abu Dis
College of Da'wah and Fundamentals of Religion
- Da’wa & Fund.

#### Turn 4

- User: what can i study
- Issue: possibly generic or too short
- Assistant: I can help with that. Do you want bachelor's options or diploma options?

#### Turn 5

- User: what was my name?
- Issue: possibly generic or too short
- Assistant: Your name is Omar.
