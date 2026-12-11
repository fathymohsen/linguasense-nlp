"""Bilingual Dataset & Corpus Builder for LinguaSense (English + Arabic)."""

import random
import re
from pathlib import Path

import pandas as pd

from .config import DATA_DIR, RANDOM_SEED, TONE_CLASSES

# ==============================================================================
# 1. ENGLISH TONE DATASET TEMPLATES (Diverse lexical & syntactic variations)
# ==============================================================================
EN_SEEDS = {
    "sad": {
        "openers": [
            "Honestly,", "Today", "Lately", "I feel so sad because", "I'm heartbroken,",
            "It hurts so much,", "I feel completely lonely,", "Sadly,", "I can't stop crying,", "",
        ],
        "cores": [
            "I feel completely empty inside and nothing brings me joy anymore",
            "losing someone you truly loved leaves a wound that never heals",
            "I have been crying alone in my room since early this morning",
            "everything I worked so hard for fell apart right before my eyes",
            "I miss the way things used to be before everything changed",
            "my heart feels so heavy today and I just want to disappear",
            "nobody seems to care or notice how much pain I am hiding",
            "hearing the bad news completely shattered my hopes for this year",
            "I feel depressed and exhausted from pretending to be okay every day",
            "walking through the house feels unbearably lonely without you here",
            "I failed the exam after studying for weeks and feel hopeless",
            "tears keep falling whenever I remember the promises we made",
            "it is painful to realize that the people you trusted walked away",
            "I feel left out and forgotten by everyone I thought was my friend",
            "the silence in this empty apartment makes me feel deeply unhappy",
            "my grandfather passed away yesterday and our whole family is grieving",
            "I am drowning in sorrow and have no energy left to keep trying",
            "every night feels darker than the one before when you feel alone",
            "I wish I could turn back time and fix all the mistakes I made",
            "my chest aches from holding back these tears all afternoon",
            "nothing worked out the way I dreamed and I feel crushed inside",
            "saying goodbye at the airport broke my heart into a million pieces",
            "I feel down today and cannot find a single reason to smile",
            "the disappointment hurts even more because I gave it my absolute best",
            "sitting alone at the end of a long day feels so miserable",
            "I feel lost, overwhelmed, and deeply sad about how things ended",
        ],
        "closers": [
            ".", "...", "😢", "💔", "😔", "I really miss them.", "",
        ],
    },
    "humor": {
        "openers": [
            "Hahaha", "Lol", "OMG haha", "Bro I'm crying laughing", "Seriously though",
            "I can't stop laughing", "Wait till you hear this", "Funniest thing ever",
            "No joke", "Dead serious haha", "LMAO", "Actually hilarious", "",
        ],
        "cores": [
            "my code compiled on the first try and now I'm suspicious",
            "I told my laptop I needed a break and it froze immediately",
            "the Wi-Fi only works when I stand on one foot near the window",
            "I came to the library to study and ended up watching cat videos for three hours",
            "my alarm clock and I have a very toxic relationship every Monday morning",
            "coffee is basically just bean soup that keeps me functioning",
            "I put my phone in my pocket and still panicked looking for it",
            "the professor said this exam will be easy and everyone started laughing nervously",
            "my bank account looks like a phone number with too many zeros in front",
            "I tried cooking healthy today and accidentally invented a new smoke signal",
            "autocorrect turned my polite email into a comedy show",
            "if sleeping were an Olympic sport I would win gold without waking up",
            "my brain has 47 tabs open and at least 12 of them are playing random songs",
            "I asked Siri for motivation and she told me to charge my phone",
            "the group project has five members and somehow I am doing all five roles",
            "I went to the gym once and checked the mirror expecting instant muscles",
            "that meme had me laughing out loud in the middle of a silent lecture",
            "even my shadow leaves me alone when it gets dark outside",
            "I started cleaning my room and found homework from two semesters ago",
            "my dog understands Python better than my roommate does",
            "told a joke about UDP and nobody got it, still waiting for an acknowledgment",
            "debugging is like being a detective in a crime movie where you are also the culprit",
            "my schedule says productive morning but my blanket disagrees strongly",
            "whoever scheduled an eight AM class clearly hates happiness",
            "I wrote a whole essay and realized I forgot to answer the actual question",
            "that punchline hit way harder than expected, I am literally wheezing",
            "funny how my motivation shows up only at two in the morning",
            "nobody told me adulthood was just deciding what to eat every single day",
            "my battery lasts longer than my attention span during long slides",
            "when the teacher says put your books away you know comedy hour is over",
        ],
        "closers": [
            "hahaha!", "lol 😂", "that cracked me up!", "haha", "😂", "too funny!",
            "best joke all week!", "I can't even!", "hehe", "",
        ],
    },
    "shouting": {
        "openers": [
            "WHAT IS WRONG WITH YOU", "STOP EVERYTHING RIGHT NOW", "ARE YOU SERIOUS",
            "I AM SO SICK OF THIS", "LISTEN TO ME", "ENOUGH IS ENOUGH",
            "HOW MANY TIMES DO I HAVE TO SAY THIS", "UNBELIEVABLE", "WAKE UP",
            "GET OUT OF HERE", "THIS IS RIDICULOUS", "SHUT UP ALREADY", "",
        ],
        "cores": [
            "STOP MAKING SO MUCH NOISE WHEN PEOPLE ARE TRYING TO WORK",
            "I TOLD YOU A HUNDRED TIMES NOT TO TOUCH MY FILES",
            "NOBODY IS LISTENING TO WHAT I AM SAYING AND IT DRIVES ME CRAZY",
            "WHY WOULD YOU DELETE THE ENTIRE PROJECT RIGHT BEFORE THE DEADLINE",
            "I CANNOT BELIEVE HOW CARELESS AND LAZY THIS WHOLE TEAM IS",
            "TURN THAT MUSIC DOWN RIGHT NOW OR I AM PULLING THE PLUG",
            "YOU NEVER SHOW UP ON TIME AND THEN BLAME EVERYONE ELSE",
            "THIS SERVICE IS COMPLETELY BROKEN AND NOBODY CARES TO FIX IT",
            "STOP INTERRUPTING ME EVERY TWO SECONDS WHEN I AM TALKING",
            "HOW DARE YOU WALK IN HERE AND RUIN EVERYTHING WE BUILT",
            "I HAVE LOST ALL MY PATIENCE WITH THIS NONSENSE TODAY",
            "DO NOT LIE TO MY FACE WHEN THE PROOF IS RIGHT ON THE SCREEN",
            "WHY IS THIS TAKING FIVE HOURS FOR ONE SIMPLE TASK",
            "GET YOUR HANDS OFF MY DESK RIGHT THIS SECOND",
            "I AM DONE WAITING FOR EXCUSES THAT MAKE ZERO SENSE",
            "YOU BROKE THE SERVER AGAIN AND DIDN'T EVEN TELL ANYBODY",
            "STOP WASTING MY TIME WITH THESE STUPID QUESTIONS",
            "THIS IS TOTALLY UNACCEPTABLE AND I WANT ANSWERS NOW",
            "I AM FURIOUS THAT NOBODY BOTHERED TO CHECK THE REPORT",
            "QUIT ARGUING AND FIX THIS MESS IMMEDIATELY",
            "WHY ARE YOU STILL SITTING THERE DOING NOTHING AT ALL",
            "I WILL NOT REPEAT MYSELF ONE MORE TIME TODAY",
            "EVERY SINGLE DAY IT IS THE SAME ANNOYING PROBLEM OVER AND OVER",
            "LEAVE ME ALONE AND STOP SENDING ME THESE USELESS MESSAGES",
            "WHO GAVE YOU PERMISSION TO CHANGE MY SETTINGS LIKE THAT",
            "WHAT A COMPLETE DISASTER FROM START TO FINISH",
            "STOP ACTING LIKE NOTHING HAPPENED WHEN EVERYTHING IS ON FIRE",
            "MY HEAD IS ABOUT TO EXPLODE FROM ALL THIS CHAOS",
        ],
        "closers": [
            "!!!", "!", "RIGHT NOW!!", "!!", "I MEAN IT!", "UNBELIEVABLE!!",
        ],
    },
    "threat": {
        "openers": [
            "Listen carefully,", "This is your final warning:", "Mark my words,",
            "Trust me on this,", "Do not test me,", "I am warning you,",
            "If you are smart,", "Pay attention,", "",
        ],
        "cores": [
            "if you ever cross my path again you will seriously regret it",
            "keep talking like that and I will make sure you pay for every word",
            "stay out of my business or I will ruin everything you care about",
            "if you leak that data I will hunt you down and destroy your career",
            "watch your back on your way home tonight because I am not forgetting this",
            "do not push me unless you want to end up in the hospital",
            "I swear I will smash your laptop and break every bone if you try that",
            "you have until tomorrow morning to fix this or face ugly consequences",
            "mess with my family one more time and you will see what I am capable of",
            "if you show up near my house again you are dead meat",
            "I am going to make your life a living nightmare if you don't back off",
            "touch my car again and I will punch you straight in the face",
            "you better delete those photos before I come over and crush your phone",
            "keep ignoring my calls and I will burn your whole reputation down",
            "one more insult from you and I will teach you a painful lesson",
            "don't think you are safe behind a screen because I can find where you live",
            "I will destroy every project you touch if you report me",
            "say another word and I will hurt you badly after class",
            "you are going to suffer for what you did to us last week",
            "try to steal my credit again and I will make sure you never work here",
            "step into that room and you will not walk out without bruises",
            "I am coming for you tonight and nobody is going to stop me",
            "you will regret the day you decided to double cross me",
            "return my money by Friday or something terrible will happen to your shop",
            "keep running your mouth and I will shut it for you permanently",
            "I warned you twice already, next time it will get physical",
        ],
        "closers": [
            ".", "!", "Watch yourself.", "Remember that.", "You've been warned.", "",
        ],
    },
    "formal": {
        "openers": [
            "Dear Professor,", "Dear Hiring Committee,", "Respected Colleagues,",
            "To Whom It May Concern,", "Dear Dr. Johnson,", "Good morning,",
            "Esteemed Members of the Board,", "Dear Admissions Office,", "",
        ],
        "cores": [
            "I am writing to formally request an extension for the upcoming research submission",
            "please find attached the finalized quarterly report for your review and approval",
            "we kindly ask you to confirm your attendance at Thursday's academic symposium",
            "pursuant to our previous correspondence, the revised schedule has been published",
            "I would like to express my sincere gratitude for your continued guidance and support",
            "please be advised that the maintenance window will commence at midnight on Saturday",
            "we regret to inform you that the scheduled seminar has been postponed until next week",
            "kindly forward the signed agreement to the administration department at your earliest convenience",
            "the committee has thoroughly evaluated all proposals and selected three finalists",
            "I respectfully submit my application for the graduate research assistantship position",
            "furthermore, all participants are expected to adhere strictly to the ethical guidelines",
            "please do not hesitate to contact our office should you require additional clarification",
            "it is our pleasure to invite you to deliver the keynote address at the annual conference",
            "in accordance with university policy, all laboratory safety forms must be completed beforehand",
            "we appreciate your prompt attention to this matter and look forward to your response",
            "the executive board has unanimously approved the proposed curriculum updates for next semester",
            "allow me to apologize sincerely for any inconvenience caused by the unexpected delay",
            "enclosed you will find the official transcript and letters of recommendation",
            "we remain committed to maintaining the highest standards of academic excellence",
            "thank you very much for your time, consideration, and valuable feedback",
            "following our discussion, I have compiled a comprehensive summary of the findings",
            "this memorandum serves as official notice regarding the updated laboratory hours",
            "we are pleased to announce that your manuscript has been accepted for publication",
            "should any scheduling conflicts arise, please notify the coordinator prior to Friday",
            "all financial reimbursements will be processed within ten business days of submission",
        ],
        "closers": [
            "Sincerely,", "Best regards,", "Respectfully yours,", "Kind regards,",
            "Thank you for your consideration.", "",
        ],
    },
    "informal": {
        "openers": [
            "Hey bro,", "Yo dude,", "Wassup man,", "Hey bestie,", "OMG guys,",
            "Tbh,", "Ngl,", "Wait a sec,", "Hey,", "Yo,", "",
        ],
        "cores": [
            "wanna grab some coffee after class and chill for a bit",
            "I'm kinda tired today so I'm probably gonna skip the evening hangout",
            "did u finish that assignment yet cuz I barely started mine",
            "no worries at all, we can totally figure it out tomorrow morning",
            "that movie last night was super cool, u really gotta watch it",
            "just lemme know whenever u get home safe alright",
            "idk what to wear to the party tonight, any quick ideas",
            "I'm grabbing pizza on my way over, u want anything extra",
            "btw we're meeting at the cafe around five if u wanna join",
            "man that exam was lowkey tough, hope we both pass",
            "hang on I'll text u the location pin in like two minutes",
            "gonna hit the gym soon then crash early tonight",
            "ur new jacket looks awesome, where did u get it from",
            "we had such a chill vibe at the beach yesterday afternoon",
            "can u send me ur notes from yesterday's lecture pls",
            "I'm running a few mins late, save me a seat near the back",
            "honestly I just wanna stay home, order food, and binge a show",
            "cool cool, catch u later this weekend when we're both free",
            "yeah that sounds super fun, count me in for sure",
            "wait why did nobody tell me the meetup got moved to the mall",
            "my phone's at like three percent so I might disappear soon",
            "bro this traffic is crazy today, been stuck here forever",
            "just chilling with some music and snacks right now",
            "totally forgot to reply earlier, my bad",
            "let's link up after lunch and work on the slides together",
        ],
        "closers": [
            "lol", "haha", "ttyl", "bro", "idk", "tbh", "!", "",
        ],
    },
    "normal": {
        "openers": ["", "", "", "According to the schedule,", "In general,", "Usually,"],
        "cores": [
            "the train arrives at the central station at seven thirty in the morning",
            "water boils at one hundred degrees Celsius under standard atmospheric pressure",
            "the university library opens at eight AM and closes at nine PM on weekdays",
            "natural language processing combines linguistics, statistics, and computer science",
            "the supermarket down the street sells fresh vegetables, bread, and dairy products",
            "she walked to the post office to mail a package before lunch",
            "the weather forecast predicts mild temperatures and scattered clouds tomorrow",
            "students need to register their courses before the end of the add-drop period",
            "the museum displays artifacts from several ancient Mediterranean civilizations",
            "a standard keyboard has separate rows for letters, numbers, and function keys",
            "most commercial flights between Cairo and London take around five hours",
            "regular exercise and balanced nutrition contribute to overall physical health",
            "the city council announced plans to pave three main roads next month",
            "coffee beans are harvested, dried, and roasted before being ground for brewing",
            "the report contains twelve pages of data tables and quarterly charts",
            "he took the blue notebook from the shelf and wrote down the meeting date",
            "solar panels convert sunlight directly into electrical energy for residential use",
            "the chemistry lab is located on the third floor next to the staircase",
            "thousands of commuters use the metro line every weekday morning",
            "photosynthesis allows green plants to produce glucose from carbon dioxide and water",
            "the bookstore offers both printed textbooks and digital editions for students",
            "a typical laptop battery takes approximately two hours to charge completely",
            "our team meets every Tuesday afternoon to review project milestones",
            "rainwater collects in the reservoir and supplies surrounding agricultural fields",
            "the conference room has seating for thirty people and a ceiling projector",
            "birds migrate south during the autumn months in search of warmer climates",
            "each chapter in the textbook concludes with ten review exercises",
        ],
        "closers": [".", "", "."],
    },
}

EN_UNSEEN_EVAL = [
    # sad (10)
    ("I feel so sad and lonely today after everyone forgot my birthday.", "sad"),
    ("My heart is completely broken since my best friend moved far away 😢", "sad"),
    ("I couldn't hold back my tears after hearing the devastating news this morning.", "sad"),
    ("Honestly I feel exhausted and depressed from pretending everything is fine.", "sad"),
    ("Losing my pet dog left our entire house feeling empty and full of grief.", "sad"),
    ("I studied for months and still failed, I feel so hopeless and disappointed.", "sad"),
    ("Sitting alone in the dark tonight, the sorrow feels way too heavy 💔", "sad"),
    ("It hurts deeply when someone you trusted breaks your heart without caring.", "sad"),
    ("I miss my late grandmother so much whenever the holidays arrive 😔", "sad"),
    ("Nothing feels exciting anymore, I just feel down and unhappy all week.", "sad"),
    # humor (10)
    ("Why did the neural network go to therapy? It had too many hidden layers haha!", "humor"),
    ("LMAO my laptop fan sounds like an airplane taking off just from opening Chrome 😂", "humor"),
    ("I tried explaining recursion to my mom and now she keeps asking me what recursion is hehe", "humor"),
    ("Haha my wallet is like an onion, opening it makes me cry every single time!", "humor"),
    ("Funniest thing today: the professor accidentally shared his grocery list instead of the slides lol", "humor"),
    ("Bro I laughed so hard at that meme I almost dropped my coffee on the keyboard 🤣", "humor"),
    ("My sleep schedule is so broken it belongs in a museum of bad decisions hahaha", "humor"),
    ("Lol when the Wi-Fi drops for ten seconds I suddenly remember how to talk to my family", "humor"),
    ("That punchline caught me completely off guard, I am still giggling!", "humor"),
    ("Actually hilarious how I set five alarms and slept through every single one of them haha", "humor"),
    # shouting (10)
    ("WHY DID YOU TURN OFF THE COMPUTER WHILE I WAS SAVING MY WORK?!", "shouting"),
    ("STOP YELLING AT ME AND LISTEN FOR FIVE SECONDS!!", "shouting"),
    ("I AM COMPLETELY FED UP WITH ALL THESE BROKEN PROMISES RIGHT NOW!", "shouting"),
    ("HOW COULD YOU FORGET TO SUBMIT THE FINAL FILE AFTER I REMINDED YOU TWICE?!", "shouting"),
    ("SHUT UP AND GET OUT OF MY OFFICE THIS INSTANT!!", "shouting"),
    ("THIS IS THE WORST CUSTOMER EXPERIENCE I HAVE EVER HAD IN MY LIFE!", "shouting"),
    ("STOP TOUCHING MY STUFF WITHOUT ASKING PERMISSION FIRST!!", "shouting"),
    ("ARE YOU KIDDING ME RIGHT NOW?! EVERYTHING IS COMPLETELY RUINED!", "shouting"),
    ("I HAVE HAD ENOUGH OF YOUR EXCUSES TODAY, DO YOUR JOB ALREADY!", "shouting"),
    ("QUIT IGNORING MY MESSAGES AND ANSWER THE DAMN PHONE NOW!!", "shouting"),
    # threat (10)
    ("If you tell anyone about this meeting, I will make sure you regret it for the rest of your life.", "threat"),
    ("Stay away from my brother or I will personally come and break your jaw.", "threat"),
    ("You better return what you stole before sunset, or you will pay a heavy price.", "threat"),
    ("Keep posting lies about me online and I will track you down and destroy you.", "threat"),
    ("This is your last warning: drop the complaint or watch your back everywhere you go.", "threat"),
    ("If I see you near my car again, I swear I will hurt you badly.", "threat"),
    ("Cross that line one more time and I will crush your entire career.", "threat"),
    ("Don't push me to the edge unless you want serious consequences tonight.", "threat"),
    ("I know where your shop is, so fix the refund or I will smash the windows.", "threat"),
    ("Mention my name again and you will learn what real trouble looks like.", "threat"),
    # formal (10)
    ("Dear Dr. Mansour, please find attached our final NLP project documentation for your evaluation.", "formal"),
    ("We kindly request that all attendees submit their registration forms prior to November fifteenth.", "formal"),
    ("To Whom It May Concern, I am writing to inquire about the status of my scholarship application.", "formal"),
    ("Thank you sincerely for your insightful feedback regarding our research methodology.", "formal"),
    ("Please be advised that the academic council will convene tomorrow morning at ten o'clock.", "formal"),
    ("Respectfully, we believe the proposed algorithm significantly improves classification accuracy.", "formal"),
    ("Pursuant to university regulations, laboratory access requires valid student identification.", "formal"),
    ("We regret to inform you that your travel reimbursement request could not be approved at this time.", "formal"),
    ("It is an honor to welcome our distinguished guests to the annual engineering symposium.", "formal"),
    ("Should you need any further details, please do not hesitate to reach out via official email.", "formal"),
    # informal (10)
    ("Hey man, wanna grab burgers after the lab finishes?", "informal"),
    ("Ngl I barely slept last night, gonna need like three cups of coffee lol", "informal"),
    ("Yo did u check out the new movie trailer? Looks super sick tbh", "informal"),
    ("No worries dude, just send me the link whenever u get a chance", "informal"),
    ("Btw I'm hanging out at the student lounge if anyone wants to come chill", "informal"),
    ("Omg why is this bus taking forever today, I'm gonna be late again", "informal"),
    ("Yeah totally, let's meet up at five and finish the slides together", "informal"),
    ("Wait u haven't tried that new coffee spot yet? Bro u are missing out", "informal"),
    ("Idk what's for dinner tonight, probably just gonna order takeout", "informal"),
    ("Catch u tomorrow morning buddy, get some rest tonight!", "informal"),
    # normal (10)
    ("The library closes at eight o'clock every Friday during the winter term.", "normal"),
    ("Machine learning models learn statistical patterns from labeled training examples.", "normal"),
    ("Cairo is the capital city of Egypt and lies along the Nile River.", "normal"),
    ("The bus takes approximately forty minutes to reach the downtown campus.", "normal"),
    ("She purchased two notebooks, a blue pen, and a folder from the stationery shop.", "normal"),
    ("Oxygen makes up about twenty-one percent of the Earth's atmosphere.", "normal"),
    ("The midterm examination covers chapters one through six of the textbook.", "normal"),
    ("He checked the weather forecast before packing his suitcase for the trip.", "normal"),
    ("Fresh apples and oranges are arranged near the entrance of the grocery store.", "normal"),
    ("The software update includes bug fixes and improved memory management.", "normal"),
]

# ==============================================================================
# 2. ARABIC TONE DATASET TEMPLATES (MSA + Egyptian Colloquial)
# ==============================================================================
AR_SEEDS = {
    "sad": {
        "openers": [
            "بصراحة", "النهاردة", "والله", "انا حزين اوي عشان", "قلبي مكسور،",
            "بجد مخنوق،", "حاسس بوحدة رهيبة،", "للأسف،", "مش قادر امسك دموعي،", "",
        ],
        "cores": [
            "حاسس اني مخنوق وتعبان نفسيا ومفيش اي حاجة قادرة تفرحني",
            "فقدان شخص غالي عليك بيسيب وجع كبير في القلب مش بيروح ابدا",
            "قاعد لوحدي في الاوضة وبعيط من الصبح ومحدش حاسس بيا خالص",
            "كل حاجة تعبت فيها طول السنة ضاعت في لحظة قدام عيني",
            "وحشني الايام الحلوة اللي كنا بنضحك فيها قبل ما الدنيا تتغير",
            "قلبي واجعني اوي النهاردة وحاسس ان الدنيا كلها ضاقت بيا",
            "محدش بيسأل عليا ولا حاسس بكمية الألم والزعل اللي جوايا",
            "الخبر الوحش ده كسر فرحتي وخلاني ادخل في حالة اكتئاب شديدة",
            "تعبان من كتر ما بمثل اني كويس وانا من جوايا مكسور ومقهور",
            "البيت بقى فاضي وموحش جدا من غير وجودك معانا على السفرة",
            "سقطت في المادة رغم اني ذاكرت كتير وحاسس بيأس واحباط كبير",
            "دموعي بتنزل لوحدها كل ما افتكر الذكريات القديمة اللي بينا",
            "صعب اوي لما تكتشف ان اقرب الناس ليك اتخلوا عنك في وقت شدتك",
            "حاسس اني وحيد وماليش حد احكيله الهموم اللي شايلها لوحدي",
            "السكون والوحدة بالليل بيخلوا الحزن يزيد جوايا بشكل مش طبيعي",
            "جدي توفي امبارح والبيت كله مليان حزن وبكاء على فراقه",
            "مش قادر اكمل يومي من كتر الحزن والضيق اللي حاسس بيه دلوقتي",
            "كل ليلة بتعدي اصعب من اللي قبلها وانا شايل هم الدنيا على كتفي",
            "نفسي الزمن يرجع لورا عشان اصلح الغلطة اللي خسرتني اغلى الناس",
            "صدري واجعني من كتر الكتمان والدموع اللي حابسها طول اليوم",
            "مفيش اي حاجة مشيت زي ما كنت بحلم وحاسس بخيبة امل كبيرة",
            "لحظة الوداع في المطار كسرت قلبي وخلتني اعيط زي الاطفال",
            "حزين جدا النهاردة ومش لاقي اي سبب يخليني ابتسم حتى مجاملة",
            "الوجع اكبر بكتير لما تدي كل طاقتك وفي الاخر تلاقي الخذلان",
            "القعاد لوحدك في اخر اليوم وانت زعلان احساس مؤلم جدا",
            "حاسس بضياع وحزن عميق بعد ما خسرت الشغل اللي كنت بحبه",
        ],
        "closers": [
            ".", "...", "😢", "💔", "😔", "ربنا يصبرني.", "",
        ],
    },
    "humor": {
        "openers": [
            "هههههه", "يخربيت الضحك", "والله فصلتني ضحك", "موتني من الضحك", "نكتة جامدة اوي",
            "مش قادر ابطل ضحك", "اسمع دي بقى", "بجد مسخرة", "عسل اوي", "",
        ],
        "cores": [
            "الكود اشتغل من اول مرة وانا دلوقتي شاكك ان فيه مصيبة مستخبية",
            "قلت للموبايل هنام بدري قام فتحلي فيديوهات قطط لحد الفجر",
            "النت عندنا في البيت بيشتغل بس لما اقف على رجل واحدة جنب الشباك",
            "دخلت المكتبة عشان اذاكر بجد طلعت بقيت حافظ اسماء كل اللي قاعدين",
            "المنبه بتاعي بيرن كل يوم الصبح عشان يفكرني اني هكمل نوم عادي",
            "حسابي في البنك بقى شبه رقم التليفون بس كله اصفار على الشمال",
            "حاولت اطبخ اكل صحي النهاردة الجيران افتكروا فيه حريقة في المطبخ",
            "الدكتور قال الامتحان سهل والدفعة كلها فضلت تضحك من الصدمة",
            "بدور على النظارة بقالي نص ساعة وفي الاخر طلعت لابسها على عيني",
            "مشروع التخرج خمس افراد وانا لوحدي قايم بدور الخمسة وزيادة",
            "روحت الجيم يوم واحد وببص في المراية مستني العضلات تطلع في نفس اللحظة",
            "الكوميكس بتاع امبارح فصلني ضحك قدام الناس في المواصلات",
            "المصطلحات اللي في الكتاب خلتني اكلم نفسي بالانجليزي في الحلم",
            "المصحح التلقائي بوظ الرسالة الرسمية وخلاها نكتة الاسبوع",
            "لو النوم كان بطولة اوليمبية كنت جبت الميدالية الذهبية وانا نايم",
            "جربت اعمل دايت يومين وبعدين افتكرت ان الشاورما بتزعل لو اتسابت",
            "بطارية الموبايل بتعيش اطول من تركيزي في المحاضرة التالتة",
            "صاحبي بيقولي انا جاي في الطريق وهو لسه اصلا مصحاش من النوم",
            "الموقف ده كوميدي بشكل مش طبيعي هقع على الارض من كتر الضحك",
            "سألت الذكاء الاصطناعي على نكتة طلع دمه اخف من نص صحابي",
            "كل ما افتح الكتاب عشان اراجع تجيلي رغبة مفاجئة اني ارتب الدولاب",
            "قعدت اشرح النكتة لصاحبي نص ساعة وفي الاخر ضحك عشان يجاملني",
            "اول يوم جامعة شكلي منظم وبعد اسبوع بقيت شبه اللي صاحي من غيبوبة",
            "الميم ده بجد اسطوري هموت من الضحك كل ما اشوفه",
            "الجو حر لدرجة ان المروحة نفسها محتاجة مروحة جنبها",
            "القطة بتبصلي بصه كأني انا اللي قاعد في بيتها مش العكس",
        ],
        "closers": [
            "ههههه!", "😂", "🤣", "يخربيت العسل!", "هموت من الضحك!", "ههه", "مسخرة والله!", "",
        ],
    },
    "shouting": {
        "openers": [
            "كفاية بقى!", "ايه الاستهبال ده!", "بطلوا دوشة!", "اسمعني كويس!", "زهقت منكم!",
            "انت مبتفهمش خالص!", "حرام عليكم!", "اخرس خالص!", "مش معقول كده!", "يا نهار اسود!", "",
        ],
        "cores": [
            "كم مرة قلتلك متلمسش الملفات بتاعتي من غير ما تستأذن الاول",
            "بطلوا تضحكوا بصوت عالي والناس مركزة في الشغل قدامكم",
            "هو انتو ازاي مسحتوا المشروع كله قبل التسليم بساعتين بس",
            "انا خلاص جبت اخري من الكسل وعدم المسؤولية اللي في الفريق ده",
            "وطي صوت الاغاني ده حالا بدل ما افصل الكهربا عن الشقة كلها",
            "كل يوم تتأخر عن الميعاد وترجع تطلع اعذار ملهاش اي لازمة",
            "النظام بايظ خالص ومحدش فيكم كلف نفسه يدور على المشكلة فين",
            "بطل تقاطعني كل ثانيتين وانا بتكلم عشان اتعصبت بجد",
            "مش هسمحلك تكلمني بالطريقة المستفزة دي تاني قدام الناس",
            "ايه القرف والاهمال اللي احنا شايفينه في التقرير ده يا جماعة",
            "انا زهقت من الانتظار والوعود الفاضية اللي مش بتتنفذ ابدا",
            "متكذبش في وشي والحقيقة كلها باينة قدام عيني على الشاشة",
            "ليه مهمة بسيطة زي دي تاخد منكم خمس ساعات ومفيش نتيجة",
            "شيل ايدك من على المكتب حالا واخرج برا الاوضة دلوقتي",
            "انتو بوظتوا السيرفر تاني ومحدش حتى قال ان فيه مشكلة",
            "بطل تضيع وقتي في كلام فاضي واسئلة ملهاش معنى",
            "الوضع ده بقى لا يطاق وعايز تفسير فوري للي حصل النهاردة",
            "محدش فيكم بيفكر يراجع شغله قبل ما يبعته للدكتور ليه",
            "اسكت بقى وبطل مجادلة على الفاضي صلح المصيبة دي حالا",
            "قاعد تتفرج على ايه وسايب الشغل كله متعطل كده ليه",
            "مش هعيد كلامي تاني النهاردة اتصرفوا بسرعة وخلصوني",
            "نفس الغلطة الغبية بتتكرر كل اسبوع ومفيش فايدة فيكم",
            "سيبوني في حالي بقى وبطلوا تبعتولي الرسايل المستفزة دي",
            "مين اداك الحق تغير الاعدادات من دماغك وتبوظ الدنيا",
            "دماغي هتنفجر من كتر الصداع والزعيق اللي حواليا ده",
        ],
        "closers": [
            "!!!", "!!", "حالا!!", "كفاية بقى!", "مش معقول!", "!",
        ],
    },
    "threat": {
        "openers": [
            "اسمعني كويس،", "ده اخر تحذير ليك،", "خلي بالك من كلامك،", "صدقني،",
            "متجربش صبري،", "انا بحذرك،", "اسمع الكلمتين دول،", "",
        ],
        "cores": [
            "لو قربت من المكان ده تاني هتندم طول عمرك ومحدش هيلحقك",
            "لو فتحت بقك بكلمة زيادة هاجي بنفسي واكسرلك دماغك",
            "ابعد عن طريقي احسنلك بدل ما ادمرلك مستقبلك وشغلك كله",
            "لو سربت البيانات دي مش هسيبك وهنتقم منك انت وعيلتك",
            "خلي بالك من نفسك وانت مروح بالليل عشان حسابك تقل معايا",
            "متخلينيش اخرج عن شعوري عشان هأذيك ومش هرحمك المرة دي",
            "هكسرلك اللاب توب على راسك لو مسمعتش الكلام قبل بكرة",
            "قدامك لبكرة الصبح ترجع الفلوس والا هتشوف عواقب عمرك ما تخيلتها",
            "لو اتعرضت لاخويا تاني هموتك ومش هيهمني اي حاجة",
            "اياك تظهر قدام بيتي تاني والا هضربك قدام الشارع كله",
            "هخلي حياتك جحيم لو ما مسحتش الكلام ده من عندك حالا",
            "لو لمست العربية تاني هقطع ايدك واخليك عبرة لغيرك",
            "متفتكرش انك بعيد عن ايدي انا عارف عنوانك وهجيلك لحد عندك",
            "هخربلك سمعتك في الكلية كلها لو بلغت عن الموضوع ده",
            "كلمة كمان منك وهتشوف وش تاني خالص بعد المحاضرة",
            "هتدفع تمن الغلطة دي غالي اوي ومش هتقدر تهرب مني",
            "لو دخلت القاعة دي بكرة مش هتخرج منها سليم على رجليك",
            "انا مستنيك برا الباب وهوريك الضرب بجد بيبقى عامل ازاي",
            "هتندم على اليوم اللي فكرت فيه تلعب معايا اللعبة دي",
            "رجع الحاجة لاصحابها قبل المغرب والا هحرقلك المحل باللي فيه",
            "اخر مرة بحذرك بهدوء، المرة الجاية هيبقى فيها دم وبهدلة",
            "لو شفتك بتتكلم عليا تاني هزعلك جامد ومحدش هيعرف يحوشني",
            "اقسم بالله هدمر كل مشروع بتشتغل عليه لو وقفت في وشي",
            "احذف الصور دي دلوقتي حالا قبل ما اجي اكسرلك الموبايل",
        ],
        "closers": [
            ".", "!", "وانت حر بقى.", "افتكر كلامي كويس.", "ده اخر تحذير.", "",
        ],
    },
    "formal": {
        "openers": [
            "السيد الأستاذ الدكتور،", "حضرات السادة أعضاء اللجنة المحترمين،", "تحية طيبة وبعد،",
            "السيد مدير الموارد البشرية المحترم،", "معالي العميد الموقر،", "السلام عليكم ورحمة الله وبركاته،",
            "السادة الزملاء الأفاضل،", "",
        ],
        "cores": [
            "نتشرف بإحاطة سيادتكم علماً بأن موعد مناقشة المشروع قد تقرر يوم الخميس القادم",
            "نرجو من حضراتكم التكرم بالموافقة على مد فترة تسليم البحث العلمي أسبوعاً إضافياً",
            "مرفق لسيادتكم التقرير الربع سنوي متضمناً كافة النتائج والإحصائيات المعتمدة",
            "بناءً على التعليمات الصادرة من مجلس الكلية يرجى الالتزام بمواعيد الحضور الرسمية",
            "أتقدم لسيادتكم بخالص الشكر والتقدير على دعمكم المستمر وتوجيهاتكم القيمة",
            "يرجى العلم بأنه سيتم إجراء صيانة دورية للخوادم مساء يوم الجمعة المقبل",
            "نعتذر لسيادتكم عن أي تأخير غير مقصود في الرد على المراسلات السابقة",
            "تتشرف إدارة الجامعة بدعوة سيادتكم لحضور الندوة السنوية للذكاء الاصطناعي",
            "نود التأكيد على ضرورة استيفاء جميع الأوراق المطلوبة وتقديمها لمكتب شؤون الطلاب",
            "لقد قامت اللجنة العلمية بمراجعة كافة المقترحات البحثية واختيار أفضل ثلاثة مشاريع",
            "أرفع إلى سيادتكم هذا الطلب راجياً التفضل بالنظر فيه والموافقة عليه",
            "وفقاً للوائح المعمول بها يجب توثيق جميع المصادر العلمية داخل التقرير النهائي",
            "يسعدنا إبلاغكم بقبول الورقة البحثية الخاصة بكم للنشر في المؤتمر الدولي القادم",
            "في حال وجود أي استفسار إضافي يرجى التواصل عبر البريد الإلكتروني الرسمي للقسم",
            "نؤكد التزامنا الكامل بتطبيق أعلى معايير الجودة الأكاديمية والمهنية",
            "أرجو من سيادتكم قبول فائق الاحترام والتقدير على حسن تعاونكم معنا",
            "بموجب هذا الخطاب نحيطكم علماً بتحديث جدول المحاضرات للفصل الدراسي الحالي",
            "نأمل من السادة المشاركين تأكيد الحضور قبل نهاية الأسبوع الجاري",
            "تم اعتماد الميزانية المقترحة من قبل مجلس الإدارة بالإجماع خلال الجلسة الأخيرة",
            "وتفضلوا بقبول وافر التحية وعظيم الاحترام والتقدير",
            "تتقدم الكلية بخالص التهاني للطلاب الفائزين في مسابقة البرمجة المحلية",
            "نحيط سيادتكم علماً بأن جميع المستندات الرسمية قد تم حفظها في الأرشيف الإلكتروني",
            "نرجو التكرم بمراجعة المسودة النهائية وإبداء ملاحظاتكم الكريمة قبل الطباعة",
            "عليه فقد تقرر تأجيل الاجتماع الدوري إلى الأسبوع المقبل في نفس الموعد",
        ],
        "closers": [
            "وتفضلوا بقبول فائق الاحترام.", "مع خالص التحية والتقدير.", "مقدمه لسيادتكم.",
            "شاكرين لكم حسن تعاونكم.", "",
        ],
    },
    "informal": {
        "openers": [
            "ازيك يا صاحبي،", "يا اسطى،", "بقولك ايه يا معلم،", "ايه الاخبار يا عم،",
            "بص يا سيدي،", "يا زميلي،", "سلامو عليكو،", "بجد،", "",
        ],
        "cores": [
            "تيجي نشرب قهوة بعد السكشن ونقعد شوية ندردش مع الشباب",
            "انا تعبان شوية النهاردة فغالبا مش هقدر انزل الخروجة بالليل",
            "خلصت الشيت ولا لسه عشان انا لسه بادئ فيه من شوية",
            "متقلقش خالص يا عم هنظبط كل حاجة بكرة الصبح قبل المحاضرة",
            "الفيلم بتاع امبارح كان جامد اوي لازم تدخل تتفرج عليه",
            "ابقى طمني اول ما توصل البيت بالسلامة ماشي",
            "مش عارف البس ايه النهاردة في الفرح قوليلي رأيك بسرعة",
            "انا معدي اجيب بيتزا وانا جاي تحب اجيبلك حاجة معايا",
            "على فكرة هنتقابل في الكافيه الساعة خمسة لو فاضي تعالى",
            "يا عم الامتحان كان رخم شوية بس ان شاء الله نعدي على خير",
            "استنى هبعتلك اللوكيشن على الواتساب في دقيقة واحدة",
            "هروح الجيم شوية وبعدين ارجع انام بدري النهاردة",
            "الجاكيت الجديد بتاعك شكله تحفة جبته منين ده",
            "قضينا يوم رايق اوي على البحر امبارح والجو كان جميل",
            "ممكن تبعتلي صور محاضرة امبارح عشان مكنتش مركز خالص",
            "انا متأخر عشر دقايق احجزلي كرسي جنبك في الاخر",
            "صراحة نفسي اقعد في البيت اطلب اكل واتفرج على مسلسل وخلاص",
            "تمام يا معلم اشوفك الويك اند الجاي لما نبقى فاضيين",
            "يلا بينا الفكرة دي حلوة اوي انا معاكم اكيد",
            "هو محدش قالي ليه ان الخروجة اتنقلت المول الجديد",
            "البطارية بتاعتي ثلاثة في المية ممكن الموبايل يفصل في اي لحظة",
            "الزحمة النهاردة في الشارع مش طبيعية قاعد في العربية بقالي ساعة",
            "مريح شوية في البيت بسمع مزيكا وبشرب شاي بالنعناع",
            "معلش نسيت ارد عليك بدري كنت مشغول في البيت",
            "تعالى نتجمع بعد الغدا ونخلص السلايدات سوا في ساعة",
        ],
        "closers": [
            "يا صاحبي", "خالص", "تمام؟", "يلا", "بجد", "!", "",
        ],
    },
    "normal": {
        "openers": ["", "", "", "بشكل عام،", "عادة،", "حسب الجدول،"],
        "cores": [
            "يصل القطار السريع إلى محطة القاهرة في تمام الساعة السابعة والنصف صباحاً",
            "يغلي الماء النقي عند درجة حرارة مئة مئوية تحت الضغط الجوي المعتاد",
            "تفتح مكتبة الكلية أبوابها للطلاب من الثامنة صباحاً حتى الخامسة مساءً",
            "تجمع معالجة اللغات الطبيعية بين علم اللغويات والرياضيات وعلوم الحاسب",
            "يبيع المتجر المجاور الخضروات الطازجة والخبز ومنتجات الألبان يومياً",
            "ذهبت إلى مكتب البريد لإرسال طرد بريدي قبل موعد الغداء",
            "تشير توقعات الطقس غداً إلى درجات حرارة معتدلة مع ظهور بعض السحب",
            "يقوم الطلاب بتسجيل المواد الدراسية قبل انتهاء الأسبوع الأول من الترم",
            "يعرض المتحف المصري قطعاً أثرية تعود إلى عدة عصور تاريخية قديمة",
            "تحتوي لوحة المفاتيح القياسية على صفوف منفصلة للحروف والأرقام والرموز",
            "تستغرق معظم الرحلات الجوية بين القاهرة والرياض حوالي ساعتين ونصف",
            "تساهم ممارسة الرياضة بانتظام والتغذية السليمة في تحسين الصحة العامة",
            "أعلنت المحافظة عن خطة لرصف ثلاثة شوارع رئيسية خلال الشهر القادم",
            "يتم تحميص حبوب القهوة وتجفيفها قبل طحنها وإعدادها للشرب",
            "يتكون التقرير الإحصائي من اثنتي عشرة صفحة تشمل الجداول والرسوم البيانية",
            "أخذ الطالب الدفتر الأزرق من الرف وكتب عليه ملاحظات الاجتماع",
            "تحول الألواح الشمسية ضوء الشمس مباشرة إلى طاقة كهربائية للاستخدام المنزلي",
            "يقع معمل الحاسب الآلي في الطابق الثالث بجوار قاعة المحاضرات الكبرى",
            "يستخدم آلاف الركاب خطوط مترو الأنفاق يومياً للتنقل داخل المدينة",
            "تعتمد النباتات الخضراء على عملية البناء الضوئي لإنتاج الغذاء من ضوء الشمس",
            "توفر المكتبة النسخ الورقية والرقمية لجميع المقررات الجامعية المعتمدة",
            "يستغرق شحن بطارية الحاسوب المحمول بالكامل حوالي ساعتين تقريباً",
            "يجتمع فريق العمل كل يوم ثلاثاء لمراجعة ما تم إنجازه خلال الأسبوع",
            "تتجمع مياه الأمطار في الخزان الرئيسي لري الأراضي الزراعية المحيطة",
            "تتسع قاعة المؤتمرات لثلاثين شخصاً وتضم شاشة عرض حديثة",
            "تهاجر بعض أنواع الطيور جنوباً في فصل الخريف بحثاً عن مناخ أكثر دفئاً",
            "ينتهي كل فصل في الكتاب الجامعي بمجموعة من التمارين التطبيقية",
        ],
        "closers": [".", "", "."],
    },
}

AR_UNSEEN_EVAL = [
    # humor (10)
    ("هههههه صاحبي ذاكر المادة غلط وفي الاخر جاب اعلى مني في الامتحان 😂", "humor"),
    ("فصلتني ضحك والله، الجملة دي لازم تتحط في كتاب النكت العربي 🤣", "humor"),
    ("موتني من الضحك لما قلت للدكتور ان الكلب اكل الكود بتاعي ههه", "humor"),
    ("كوميديا سوداء اني اظبط خمس منبهات واصحى على صوت ماما برضه ههههه", "humor"),
    ("بجد مسخرة، فتحت اللاب توب عشان اكتب البحث لقيت نفسي بتفرج على ماتش كورة", "humor"),
    ("القهوة هي الحاجة الوحيدة اللي بتخليني اتعامل مع البشر من غير ما اضحك بعصبية 😂", "humor"),
    ("يا عم ده انا بنام في المواصلات اكتر ما بنام على سريري في البيت هههه", "humor"),
    ("نكتة جامدة اوي بس لو قلتها في الشغل هيطردونا كلنا النهاردة", "humor"),
    ("عسل اوي الرد بتاعك ده بجد ضحكت لحد ما دمعت 🤣", "humor"),
    ("النت عندنا بطيء لدرجة اني ببعت الرسالة بالبريد اسرع ههههه", "humor"),
    # shouting (10)
    ("انتو ازاي سايبين الدنيا بايظة كده ومحدش بيتحرك خالص!!", "shouting"),
    ("كفاية اعذار فاضية بقى وركزوا في الشغل اللي ورانا دلوقتي!", "shouting"),
    ("اخرس خالص ومش عايز اسمع نفس حد فيكم لحد ما اخلص كلامي!!", "shouting"),
    ("ليه محدش رد على تليفوناتي من الصبح؟! ايه الاستهبال ده!", "shouting"),
    ("بطلوا خبط وزعيق برة الاوضة انا مش عارف اركز في كلمة واحدة!!", "shouting"),
    ("حرام عليكم ضيعتوا تعب شهر كامل في خمس دقايق عشان غلطة تافهة!", "shouting"),
    ("انا زهقت من التكرار الف مرة قلتلكم تقفلوا الباب وراكم!!", "shouting"),
    ("ايه القرف ده! الخدمة هنا سيئة جدا ومفيش اي احترام للوقت!", "shouting"),
    ("بطل تضحك وانت بتتكلم معايا الموضوع مش هزار خالص!!", "shouting"),
    ("اطلع برة المكتب حالا ومشوفش وشك هنا تاني النهاردة!", "shouting"),
    # threat (10)
    ("لو اتكلمت عني بكلمة وحشة تاني هقطع لسانك ومحدش هيقدر يحوشني عنك.", "threat"),
    ("خلي بالك من نفسك الايام الجاية عشان اللي عملته مش هيعدي على خير.", "threat"),
    ("رجع الفلوس اللي خدتها قبل بليل والا هاجي اكسرلك المحل كله.", "threat"),
    ("اياك اشوفك مقرب من اختي تاني والا هموتك بايدي.", "threat"),
    ("ده اخر انذار ليك: امسح البوست ده حالا والا هتشوف عواقب وحشة اوي.", "threat"),
    ("لو بلغت المدير باللي حصل هدمرلك مستقبلك هنا ومش هسيبك في حالك.", "threat"),
    ("مستنيك برة الجامعة بعد المحاضرة وهعرفك مقامك بالضرب.", "threat"),
    ("متفتكرش اني نسيت، هتدفع تمن الغلطة دي غالي جدا قريب اوي.", "threat"),
    ("لو لمست حاجتي تاني هكسرلك ايدك قدام الدفعة كلها.", "threat"),
    ("اقفل بقك احسنلك بدل ما اخليك تندم على اليوم اللي اتولدت فيه.", "threat"),
    # formal (10)
    ("السيد الدكتور مشرف المشروع، نرجو من سيادتكم مراجعة النسخة الأولية وإفادتنا بملاحظاتكم.", "formal"),
    ("تتشرف كلية الحاسبات والمعلومات بدعوة سيادتكم لحضور حفل تخرج الدفعة الجديدة.", "formal"),
    ("مرفق لسيادتكم السيرة الذاتية وخطاب التوصية الخاص بالتقديم على المنحة الدراسية.", "formal"),
    ("تحية طيبة وبعد، أرجو التكرم بالموافقة على إجازة اعتيادية لمدة يومين.", "formal"),
    ("بناءً على قرارات المجلس الأعلى، تبدأ الامتحانات النهائية في منتصف شهر يناير.", "formal"),
    ("نود إحاطة حضراتكم علماً بأن القاعة قد تم نقلها إلى المبنى الإداري الجديد.", "formal"),
    ("خالص الشكر والتقدير للسادة الأساتذة على ما بذلوه من جهد طوال الفصل الدراسي.", "formal"),
    ("يرجى من جميع الباحثين الالتزام بقواعد التوثيق الأكاديمي عند كتابة التقارير.", "formal"),
    ("نعتذر لسيادتكم عن التأخير الطارئ ونؤكد أن الطلب قيد المراجعة حالياً.", "formal"),
    ("وتفضلوا بقبول فائق الاحترام والتقدير على تعاونكم الدائم معنا.", "formal"),
    # informal (10)
    ("ازيك يا عم عامل ايه؟ بقالنا كتير متقابلناش والله", "informal"),
    ("يا اسطى ابعتلي الكود بتاع اللاب عشان اللاب توب بتاعي هنج خالص", "informal"),
    ("متقلقش يا صاحبي كل حاجة هتخلص في ميعادها ان شاء الله", "informal"),
    ("تعالى ننزل نشرب عصير قصب ونتمشى شوية على الكورنيش", "informal"),
    ("بصراحة الماتش امبارح كان حكاية بس الجون التاني ضيع الفرحة", "informal"),
    ("انا رايح اجيب سندوتشات شاورما حد عايز معايا ولا كلكم اتغديتوا؟", "informal"),
    ("تمام يا معلم هكلمك اول ما اخلص الشغل الساعة ستة", "informal"),
    ("هو انت لسه صاحي لحد دلوقتي؟ روح نام يا ابني ورانا جامعة الصبح", "informal"),
    ("يا سلام لو بكرة يطلع اجازة ونقضي اليوم كله في البيت راحة", "informal"),
    ("خلاص اشطا، نتقابل قدام البوابة الرئيسية كمان نص ساعة", "informal"),
    # normal (10)
    ("تقع مدينة الإسكندرية على ساحل البحر الأبيض المتوسط في شمال مصر.", "normal"),
    ("يتكون العام الدراسي في الجامعات من فصلين دراسيين أساسيين.", "normal"),
    ("تستخدم الشبكات العصبية المتكررة في نمذجة البيانات التسلسلية والنصوص.", "normal"),
    ("يبدأ وقت الغداء عادة بعد الساعة الثانية ظهراً في معظم المنازل.", "normal"),
    ("اشترى الطالب ثلاثة كتب علمية من معرض الكتاب الدولي.", "normal"),
    ("تستغرق عملية تسخين الفرن الكهربائي حوالي عشر دقائق قبل الخبز.", "normal"),
    ("يحتوي المحيط الهادئ على أكبر مساحة مائية بين جميع محيطات العالم.", "normal"),
    ("تعمل الإشارات المرورية على تنظيم حركة السيارات والمشاة في التقاطعات.", "normal"),
    ("يستطيع الحاسوب معالجة ملايين العمليات الحسابية في الثانية الواحدة.", "normal"),
    ("نشر الباحثون نتائج التجارب في جدول مقارن يوضح دقة كل نموذج.", "normal"),
    # sad (10)
    ("أنا حزين ومخنوق أوي النهاردة ومش قادر أتكلم مع حد.", "sad"),
    ("قلبي مكسور من ساعة ما صاحبي سافر وسابني لوحدي 😢", "sad"),
    ("معرفتش أمسك دموعي أول ما سمعت خبر وفاة جدي الصبح.", "sad"),
    ("بصراحة حاسس باكتئاب ويأس ومفيش حاجة ليها طعم خالص.", "sad"),
    ("زعلان جداً إن تعبي طول الترم راح على الفاضي في الآخر 💔", "sad"),
    ("الوحدة بالليل بتخليني أحس بوجع وحزن ملوش آخر.", "sad"),
    ("مقهور أوي من الظلم اللي شوفته النهاردة ومش عارف أنام.", "sad"),
    ("وحشني أيام زمان لما كنا متجمعين ومحدش شايل هم الدنيا 😔", "sad"),
    ("خسرت أقرب إنسان ليا وحاسس إن الدنيا كلها سودا في عيني.", "sad"),
    ("تعبان نفسياً ومضايق جداً من اللي حصل النهاردة في البيت.", "sad"),
]

# ==============================================================================
# 3. LANGUAGE MODEL DOMAIN & CONVERSATIONAL SENTENCES
# ==============================================================================
EN_LM_EXTRA_SENTENCES = [
    # Everyday conversational & academic + NLP domain sentences (varied & natural)
    "Natural language processing is one of the most important fields in artificial intelligence.",
    "Machine learning algorithms learn patterns directly from large amounts of training data.",
    "Recurrent neural networks are designed to process sequential data like text and speech.",
    "A language model predicts the probability distribution of the next word in a sentence.",
    "Tokenization splits raw text into smaller units called words or subword tokens.",
    "Stemming removes word suffixes using simple rules while lemmatization uses vocabulary and grammar.",
    "Regular expressions are powerful tools for pattern matching and text cleaning in Python.",
    "Bag of words represents documents by counting word frequencies without keeping word order.",
    "Term frequency inverse document frequency gives higher weight to important rare words.",
    "Cosine similarity measures the angle between two document vectors in vector space.",
    "Part of speech tagging assigns grammatical labels such as noun verb and adjective to words.",
    "Named entity recognition identifies people organizations locations and dates in raw text.",
    "Deep learning models use multiple layers to learn hierarchical representations of data.",
    "Neural networks adjust their weights during training using backpropagation and gradient descent.",
    "Long short term memory networks solve the vanishing gradient problem in standard recurrent networks.",
    "Cross validation helps estimate how well a machine learning model generalizes to unseen data.",
    "Overfitting happens when a model memorizes training examples instead of learning general rules.",
    "Confusion matrices show true positives false positives true negatives and false negatives.",
    "Precision recall and F1 score are essential evaluation metrics for text classification.",
    "Perplexity measures how well a language model predicts a sequence of held out words.",
    "Thank you very much for your help with the presentation today.",
    "Please let me know if you have any questions about the final project.",
    "I am going to the university library to study for tomorrow's exam.",
    "We need to submit our assignment before the deadline on Friday afternoon.",
    "The weather today is sunny and pleasant with a light breeze.",
    "She opened the book and started reading the first chapter carefully.",
    "He went to the store to buy fresh bread coffee and milk.",
    "They are planning to travel to Alexandria next weekend by train.",
    "Can you help me understand how this algorithm works step by step.",
    "Good morning everyone and welcome to our natural language processing course.",
    "I want to go to the cafe with my friends after class.",
    "The student wrote a clean Python script to analyze the customer reviews.",
    "This model achieves high accuracy on both English and Arabic text.",
    "Stop words are common words like the and is that often carry little meaning.",
    "Removing stop words can sometimes hurt sentiment analysis when negation words are removed.",
    "Case folding converts all uppercase letters into lowercase letters for normalization.",
    "Information retrieval systems rank documents according to their relevance to the query.",
    "Supervised learning requires labeled training pairs of inputs and target outputs.",
    "Training loss usually decreases steadily as the optimizer updates the model weights.",
    "Validation loss helps detect when the neural network starts to overfit the training set.",
]

AR_LM_CORPUS_SENTENCES = [
    # Greetings & Everyday MSA + Egyptian
    "السلام عليكم ورحمة الله وبركاته أهلاً بكم في مشروع معالجة اللغات الطبيعية",
    "صباح الخير يا أصدقائي أتمنى لكم يوماً سعيداً ومليئاً بالنجاح",
    "مساء الخير كيف حالك اليوم وكيف تسير أمور الدراسة والعمل",
    "شكراً جزيلاً لك على مساعدتك الكريمة وتعاونك المستمر معنا",
    "أهلاً وسهلاً بك في كلية الحاسبات والذكاء الاصطناعي بالجامعة",
    "أنا ذاهب إلى الجامعة صباح اليوم لحضور محاضرة الذكاء الاصطناعي",
    "نحن نعمل معاً على تطوير نظام ذكي لتحليل النصوص العربية والإنجليزية",
    "الطقس اليوم جميل ومعتدل والسماء صافية في مدينة القاهرة",
    "ذهبت إلى المكتبة لقراءة كتاب جديد عن تعلم الآلة والشبكات العصبية",
    "يجب علينا تسليم المشروع النهائي قبل نهاية الأسبوع القادم إن شاء الله",
    "من فضلك أرسل لي الملف عبر البريد الإلكتروني عندما تنتهي من المراجعة",
    "أتمنى أن ينال هذا العرض التقديمي إعجابكم وإعجاب الدكتور المشرف",
    "ازيك يا صاحبي عامل ايه النهاردة وايه أخبار المذاكرة والامتحانات",
    "أنا رايح الجامعة دلوقتي عشان عندي سكشن مهم الساعة عشرة الصبح",
    "ممكن تبعتلي المحاضرة بتاعة امبارح على الواتساب لو سمحت",
    "إحنا هنتقابل قدام بوابة الكلية بعد ما المحاضرة تخلص مباشرة",
    "يلا بينا نشرب قهوة ونراجع خطوات المشروع مع بعض في المكتبة",
    "متقلقش خالص يا معلم كل حاجة هتخلص في وقتها وهتبقى تمام",
    "بصراحة الشغل ده ممتاز جداً والنتائج طلعت أحسن من المتوقع بكتير",
    "أنا تعبان شوية النهاردة ومحتاج أروح البيت أنام بدري شوية",
    # NLP & AI Academic Sentences in Arabic
    "معالجة اللغات الطبيعية هي فرع مهم من فروع الذكاء الاصطناعي وعلوم الحاسب",
    "تساعد خوارزميات تعلم الآلة الحاسوب على فهم وتحليل اللغة البشرية بدقة",
    "التعبيرات النمطية تستخدم في البحث عن الأنماط النصية وتنظيف البيانات بسرعة",
    "تقطيع النصوص هو الخطوة الأولى لتحويل الجملة إلى كلمات أو وحدات صغيرة",
    "إزالة كلمات التوقف تقلل حجم المفردات ولكن قد تؤثر على تحليل المشاعر والنفي",
    "الفرق بين التجذير والرد إلى الأصل أن الرد إلى الأصل يحافظ على معنى الكلمة الصحيح",
    "تمييز الكيانات المسماة يحدد أسماء الأشخاص والأماكن والمؤسسات داخل النص",
    "تحديد أقسام الكلام يصنف كل كلمة إلى اسم أو فعل أو حرف أو صفة",
    "حقيبة الكلمات تمثل النص كمتجه يعتمد على تكرار كل كلمة في القاموس",
    "وزن الكلمات يميز الكلمات المهمة والنادرة عن الكلمات المتكررة في جميع المستندات",
    "تشابه جيب التمام يقيس مدى تقارب جملتين أو مستندين في الفضاء المتجهي",
    "الشبكات العصبية المتكررة تعالج البيانات التسلسلية مثل الجمل والنصوص الزمنية",
    "تستخدم نماذج اللغة في التنبؤ بالكلمة القادمة وإكمال الجمل تلقائياً",
    "مقياس الحيرة يقيس جودة نموذج اللغة في توقع الكلمات غير المرئية",
    "كلما قلت قيمة مقياس الحيرة كان أداء نموذج اللغة أفضل وأكثر دقة",
    "تقييم النماذج يعتمد على مقاييس الدقة والاستدعاء ومصفوفة الارتباك",
    "التحقق المتقاطع يساعد في قياس قدرة النموذج على التعميم على بيانات جديدة",
    "التعلم العميق يعتمد على طبقات متعددة لاستخراج الخصائص من النصوص والصور",
    "اللغة العربية لغة غنية بالمفردات والاشتقاقات الصرفية المتنوعة",
    "تطبيقات معالجة اللغة تشمل الترجمة الآلية وتلخيص النصوص وتحليل الآراء",
    # Formal & Daily Life Diversity
    "السيد الأستاذ الدكتور نرجو من سيادتكم الموافقة على موعد المناقشة المقترح",
    "تتشرف إدارة الكلية بدعوة جميع الطلاب لحضور المؤتمر العلمي السنوي",
    "يرجى العلم بأن الامتحان العملي سيبدأ في تمام الساعة التاسعة صباحاً",
    "أعلنت وزارة التعليم العالي عن إطلاق برامج تدريبية جديدة في مجال البرمجة",
    "يستخدم الطلاب الحاسوب المحمول في كتابة الأكواد وتشغيل التجارب البحثية",
    "القراءة اليومية تنمي المعرفة وتزيد من الثروة اللغوية لدى الإنسان",
    "تقع مدينة الإسكندرية على شاطئ البحر الأبيض المتوسط وتشتهر بمكتبتها العريقة",
    "يصل القطار من القاهرة إلى الإسكندرية في حوالي ساعتين ونصف تقريباً",
    "ممارسة الرياضة بانتظام تحافظ على صحة الجسم والعقل وتزيد النشاط",
    "اشترى الطالب كتاباً جديداً ودفتر ملاحظات من المكتبة قبل بدء المحاضرة",
    "التعاون والعمل الجماعي هما أساس النجاح في أي مشروع هندسي أو برمجي",
    "لا تتردد في طرح أي سؤال إذا احتجت إلى توضيح إضافي حول التجربة",
    "الذكاء الاصطناعي يغير مستقبل التعليم والطب والصناعة حول العالم",
    "يجب التحقق من جودة البيانات قبل تدريب أي نموذج إحصائي أو عصبي",
    "نأمل أن يساهم هذا النظام في خدمة الباحثين والطلاب الناطقين بالعربية",
]


def _build_tone_rows(seeds: dict, target_per_class: int, rng: random.Random) -> list[dict]:
    rows = []
    seen = set()
    for label in TONE_CLASSES:
        bank = seeds[label]
        openers = bank["openers"]
        cores = bank["cores"]
        closers = bank["closers"]

        candidates = []
        # Deterministic structured combinations + natural variations
        for core in cores:
            for opener in openers:
                for closer in closers:
                    parts = []
                    if opener:
                        parts.append(opener)
                    parts.append(core)
                    sent = " ".join(parts).strip()
                    if closer:
                        if closer in (".", "!", "!!", "!!!", "؟") or sent.endswith(("!", "?", "؟", ".")):
                            sent = f"{sent}{closer}" if closer not in (".",) or not sent.endswith(".") else sent
                        else:
                            sent = f"{sent} {closer}"
                    sent = re.sub(r"\s+", " ", sent).strip()
                    # Also add slight casing/punctuation jitter on some shouting/humor examples
                    if sent not in seen:
                        seen.add(sent)
                        candidates.append(sent)

        rng.shuffle(candidates)
        selected = candidates[:target_per_class]
        for text in selected:
            rows.append({"text": text, "label": label})

    rng.shuffle(rows)
    return rows


def _build_en_lm_corpus(rng: random.Random) -> list[str]:
    sentences = []
    # Try pulling clean sentences from NLTK brown corpus
    try:
        from nltk.corpus import brown
        raw_sents = brown.sents(categories=["news", "editorial", "learned", "fiction"])
        for s in raw_sents:
            if 5 <= len(s) <= 22:
                joined = " ".join(s)
                cleaned = re.sub(r"[^A-Za-z0-9\s']", " ", joined)
                cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
                words = cleaned.split()
                if 5 <= len(words) <= 22:
                    sentences.append(cleaned)
            if len(sentences) >= 2400:
                break
    except Exception:
        pass

    # Add curated modern + NLP domain sentences (repeated gently so N-gram/LSTM covers modern prompts smoothly)
    extra_clean = []
    for s in EN_LM_EXTRA_SENTENCES:
        cleaned = re.sub(r"[^A-Za-z0-9\s']", " ", s)
        cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
        if cleaned:
            extra_clean.append(cleaned)

    # Include tone normal + formal + informal sentences for richer everyday patterns
    for label in ("normal", "formal", "informal", "humor"):
        for core in EN_SEEDS[label]["cores"]:
            cleaned = re.sub(r"[^A-Za-z0-9\s']", " ", core)
            cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
            if len(cleaned.split()) >= 5:
                extra_clean.append(cleaned)

    for _ in range(12):
        sentences.extend(extra_clean)

    rng.shuffle(sentences)
    return sentences


def _build_ar_lm_corpus(rng: random.Random) -> list[str]:
    base = []
    for s in AR_LM_CORPUS_SENTENCES:
        cleaned = re.sub(r"[^\u0600-\u06FF0-9\s]", " ", s)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if cleaned:
            base.append(cleaned)

    # Pull clean cores from Arabic tone dataset (normal, formal, informal, humor)
    for label in ("normal", "formal", "informal", "humor"):
        for core in AR_SEEDS[label]["cores"]:
            cleaned = re.sub(r"[^\u0600-\u06FF0-9\s]", " ", core)
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
            if len(cleaned.split()) >= 5:
                base.append(cleaned)

    # Add compositional Arabic academic/daily variations for rich vocabulary & sequence flow
    subjects = ["الطالب", "المهندس", "الباحث", "النظام", "النموذج", "البرنامج", "المستخدم", "الفريق"]
    verbs = ["يستخدم", "يحلل", "يقرأ", "يكتب", "يطور", "يدرس", "يتوقع", "يقيس"]
    objects = [
        "النصوص العربية بدقة عالية",
        "الجمل الطويلة في معالجة اللغات",
        "الكلمات المتوقعة في الجملة",
        "نتائج الاختبار في التقرير النهائي",
        "بيانات التدريب قبل تشغيل النموذج",
        "أداء الشبكة العصبية المتكررة",
    ]
    for subj in subjects:
        for verb in verbs:
            for obj in objects:
                base.append(f"{subj} {verb} {obj}")

    sentences = []
    # Weight natural curated sentences well so LSTM learns natural Arabic grammar & phrases
    for _ in range(8):
        sentences.extend(base[:150])
    sentences.extend(base[150:])
    rng.shuffle(sentences)
    return sentences


def build_all_datasets(target_per_class: int = 380) -> dict:
    """Generate all training/test CSVs, unseen eval CSVs, and bilingual LM corpora."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(RANDOM_SEED)

    # 1. Tone datasets
    en_rows = _build_tone_rows(EN_SEEDS, target_per_class, rng)
    ar_rows = _build_tone_rows(AR_SEEDS, target_per_class, rng)

    df_en = pd.DataFrame(en_rows)
    df_ar = pd.DataFrame(ar_rows)

    df_en.to_csv(DATA_DIR / "tone_dataset_en.csv", index=False, encoding="utf-8-sig")
    df_ar.to_csv(DATA_DIR / "tone_dataset_ar.csv", index=False, encoding="utf-8-sig")

    # 2. Independent unseen stress-test sets (zero overlap guaranteed)
    df_unseen_en = pd.DataFrame(EN_UNSEEN_EVAL, columns=["text", "label"])
    df_unseen_ar = pd.DataFrame(AR_UNSEEN_EVAL, columns=["text", "label"])

    train_en_set = set(df_en["text"].str.lower())
    train_ar_set = set(df_ar["text"])
    assert len(train_en_set & set(df_unseen_en["text"].str.lower())) == 0, "EN unseen overlap detected!"
    assert len(train_ar_set & set(df_unseen_ar["text"])) == 0, "AR unseen overlap detected!"

    df_unseen_en.to_csv(DATA_DIR / "tone_eval_unseen_en.csv", index=False, encoding="utf-8-sig")
    df_unseen_ar.to_csv(DATA_DIR / "tone_eval_unseen_ar.csv", index=False, encoding="utf-8-sig")

    # 3. Language Model corpora
    en_lm = _build_en_lm_corpus(rng)
    ar_lm = _build_ar_lm_corpus(rng)

    (DATA_DIR / "lm_corpus_en.txt").write_text("\n".join(en_lm), encoding="utf-8")
    (DATA_DIR / "lm_corpus_ar.txt").write_text("\n".join(ar_lm), encoding="utf-8")

    return {
        "tone_en_rows": len(df_en),
        "tone_ar_rows": len(df_ar),
        "unseen_en_rows": len(df_unseen_en),
        "unseen_ar_rows": len(df_unseen_ar),
        "lm_en_sentences": len(en_lm),
        "lm_ar_sentences": len(ar_lm),
    }


if __name__ == "__main__":
    info = build_all_datasets()
    print("Generated datasets:", info)
