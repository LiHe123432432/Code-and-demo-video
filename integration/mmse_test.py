import json
import time
import random
from datetime import datetime
from pypinyin import lazy_pinyin
from scipy.spatial.distance import cosine
from sentence_transformers import SentenceTransformer

try:
    PYPINYIN_AVAILABLE = True
except ImportError:
    PYPINYIN_AVAILABLE = False
    print("[MMSE] 警告：pypinyin未安装，拼音匹配功能不可用")


def pinyin_match(user_input, target_words):
    if not PYPINYIN_AVAILABLE:
        return False

    try:
        user_pinyin = ''.join(lazy_pinyin(user_input))

        for word in target_words:
            word_pinyin = ''.join(lazy_pinyin(word))
            if word_pinyin in user_pinyin:
                return True

        return False
    except Exception as e:
        print(f"[拼音匹配] 错误: {e}")
        return False


class MMSETest:

    def __init__(self):
        self.test_started = False
        self.test_completed = False
        self.current_question_index = 0

        self.scores = {
            '定向力': {'score': 0, 'max_score': 10},
            '记忆力': {'score': 0, 'max_score': 3},
            '注意力和计算力': {'score': 0, 'max_score': 5},
            '回忆能力': {'score': 0, 'max_score': 3},
            '复述能力': {'score': 0, 'max_score': 1}
        }

        self.user_answers = {}

        self.memory_words = ["皮球", "国旗", "树木"]
        self.memory_words_mentioned = False

        self.questions = self._init_questions()

        self.completed_question_keys = set()

        self.current_pending_question_key = None

        self.embedding_model = None
        self.question_embeddings = {}
        self.use_semantic_similarity = True

        self.last_answer_quality = 0.5

    def _init_questions(self):
        return [
            {
                'category': '定向力',
                'question': '今天星期几来着？',
                'type': 'time_orientation',
                'key': 'day_of_week',
                'score': 1,
                'tags': ['时间', '日期', '今天', '星期', '周', '天'],
                'validate_func': self._validate_day_of_week
            },
            {
                'category': '定向力',
                'question': '今天几号了？',
                'type': 'time_orientation',
                'key': 'date',
                'score': 1,
                'tags': ['时间', '日期', '今天', '号', '几号'],
                'validate_func': self._validate_date
            },
            {
                'category': '定向力',
                'question': '现在几月份了？',
                'type': 'time_orientation',
                'key': 'month',
                'score': 1,
                'tags': ['时间', '日期', '现在', '月', '月份'],
                'validate_func': self._validate_month
            },
            {
                'category': '定向力',
                'question': '今年是哪一年？',
                'type': 'time_orientation',
                'key': 'year',
                'score': 1,
                'tags': ['时间', '日期', '年', '今年', '哪年'],
                'validate_func': self._validate_year
            },
            {
                'category': '定向力',
                'question': '现在是什么季节？',
                'type': 'time_orientation',
                'key': 'season',
                'score': 1,
                'tags': ['时间', '季节', '春', '夏', '秋', '冬', '天气'],
                'validate_func': self._validate_season
            },

            {
                'category': '定向力',
                'question': '你现在在哪个城市？',
                'type': 'place_orientation',
                'key': 'city',
                'score': 1,
                'tags': ['地点', '位置', '城市', '市', '哪里', '在哪'],
                'validate_func': self._validate_city
            },
            {
                'category': '定向力',
                'question': '你现在在哪个区？',
                'type': 'place_orientation',
                'key': 'district',
                'score': 1,
                'tags': ['地点', '位置', '区', '哪里', '在哪'],
                'validate_func': self._validate_district
            },
            {
                'category': '定向力',
                'question': '你现在在哪个街道？',
                'type': 'place_orientation',
                'key': 'street',
                'score': 1,
                'tags': ['地点', '位置', '街道', '哪里', '在哪'],
                'validate_func': self._validate_street
            },
            {
                'category': '定向力',
                'question': '你现在是在家还是在什么地方？',
                'type': 'place_orientation',
                'key': 'location',
                'score': 1,
                'tags': ['地点', '位置', '地方', '哪里', '在哪'],
                'validate_func': self._validate_location
            },
            {
                'category': '定向力',
                'question': '你现在是在第几层楼？',
                'type': 'place_orientation',
                'key': 'floor',
                'score': 1,
                'tags': ['地点', '位置', '楼层', '层', '几层', '楼'],
                'validate_func': self._validate_floor
            },

            {
                'category': '记忆力',
                'question': f'我说三个词，你记一下然后重复给我听：{self.memory_words[0]}、{self.memory_words[1]}、{self.memory_words[2]}。',
                'type': 'immediate_memory',
                'key': 'immediate_recall',
                'score': 3,
                'tags': ['记忆', '记住', '词', '重复', '名字', '东西'],
                'validate_func': self._validate_immediate_memory
            },

            {
                'category': '注意力和计算力',
                'question': '咱们来做个小游戏，从100开始，每次减7，连续减5次，这5个答案分别是多少啊？',
                'type': 'attention_calculation',
                'key': 'serial_sevens',
                'score': 5,
                'tags': ['数字', '计算', '减', '数学', '游戏', '100'],
                'validate_func': self._validate_serial_sevens
            },

            {
                'category': '回忆能力',
                'question': '请说出我刚才让你记住的三个词',
                'type': 'delayed_recall',
                'key': 'delayed_recall',
                'score': 3,
                'tags': ['记忆', '回忆', '记住', '刚才', '词', '想起'],
                'validate_func': self._validate_delayed_recall
            },

            {
                'category': '复述能力',
                'question': '跟我说一句话：四十四只石狮子。',
                'type': 'repetition',
                'key': 'repetition_1',
                'score': 1,
                'tags': ['说话', '跟着', '重复', '语言', '绕口令'],
                'validate_func': self._validate_repetition_1
            }
        ]

    def start_test(self, llm=None):
        self.test_started = True
        self.test_completed = False
        self.current_question_index = 0
        self.completed_question_keys = set()
        self.current_pending_question_key = None


        return True

    def is_test_in_progress(self):
        return self.test_started and not self.test_completed

    def get_current_question(self):
        if self.current_question_index < len(self.questions):
            return self.questions[self.current_question_index]
        return None

    def get_next_available_question(self, user_keywords=None, user_input=None):

        available_questions = []
        for q in self.questions:
            if q['key'] not in self.completed_question_keys:
                if q['key'] == 'delayed_recall' and not self.memory_words_mentioned:
                available_questions.append(q)

        if not available_questions:
            return None

        if not self.memory_words_mentioned:
            memory_question = next((q for q in available_questions if q['key'] == 'immediate_recall'), None)
            if memory_question and len(self.completed_question_keys) >= 3:
                return memory_question

        keyword_candidates = []

        if user_keywords:
            print(f"[MMSE] 用户关键词: {user_keywords}")

            scored_questions = []
            for question in available_questions:
                score = 0
                question_tags = question.get('tags', [])

                for keyword in user_keywords:
                    if keyword in question_tags:
                        score += 1

                if score > 0:
                    scored_questions.append((question, score))

            if scored_questions:
                scored_questions.sort(key=lambda x: x[1], reverse=True)

                max_score = scored_questions[0][1]

                keyword_candidates = [q for q, s in scored_questions if s == max_score]

            else:
                print("[MMSE] 无关键词匹配")

        if len(keyword_candidates) > 1 and user_input and self.use_semantic_similarity:
            selected = self.get_semantic_similar_question(user_input, keyword_candidates)
            if selected:
                return selected
            else:
                selected = random.choice(keyword_candidates)
                return selected

        elif len(keyword_candidates) == 1:
            selected = keyword_candidates[0]
            return selected

        elif user_input and self.use_semantic_similarity:
            selected = self.get_semantic_similar_question(user_input, available_questions)
            if selected:
                return selected
            else:
                return random.choice(available_questions)

        else:
            return random.choice(available_questions)

    def set_pending_question(self, question_key):
        self.current_pending_question_key = question_key

    def get_pending_question(self):
        if self.current_pending_question_key:
            for q in self.questions:
                if q['key'] == self.current_pending_question_key:
                    return q
        return None

    def record_answer(self, user_input):
        if not self.is_test_in_progress():
            return False, 0, ""

        current_q = self.get_current_question()
        if not current_q:
            return False, 0, ""

        is_correct, score, feedback = current_q['validate_func'](user_input)

        self.user_answers[current_q['key']] = {
            'question': current_q['question'],
            'answer': user_input,
            'correct': is_correct,
            'score': score
        }

        self.scores[current_q['category']]['score'] += score

        self.current_question_index += 1

        if self.current_question_index >= len(self.questions):
            self.test_completed = True

        return is_correct, score, feedback

    def record_answer_by_key(self, question_key, user_input):
        if not self.is_test_in_progress():
            return False, 0, ""

        question = None
        for q in self.questions:
            if q['key'] == question_key:
                question = q
                break

        if not question:
            return False, 0, ""

        is_correct, score, feedback = question['validate_func'](user_input)

        self.user_answers[question['key']] = {
            'question': question['question'],
            'answer': user_input,
            'correct': is_correct,
            'score': score
        }

        self.scores[question['category']]['score'] += score

        max_score = question['score']
        self.last_answer_quality = score / max_score if max_score > 0 else 0.0

        self.completed_question_keys.add(question_key)

        if self.current_pending_question_key == question_key:
            self.current_pending_question_key = None

        if len(self.completed_question_keys) >= len(self.questions):
            self.test_completed = True

        return is_correct, score, feedback

    def get_completion_status(self):
        total = len(self.questions)
        completed = len(self.completed_question_keys)
        return completed, total

    def _init_semantic_model(self):
        if self.embedding_model is not None:
            return
        try:
            model_path = './bge-large-zh-v1.5'
            self.embedding_model = SentenceTransformer(model_path)
            for q in self.questions:
                embedding = self.embedding_model.encode(q['question'])
                self.question_embeddings[q['key']] = embedding
        except ImportError:
            self.use_semantic_similarity = False
        except Exception as e:
            self.use_semantic_similarity = False

    def get_semantic_similar_question(self, user_input, candidate_questions):
        if not self.use_semantic_similarity or not candidate_questions:
            return None

        if self.embedding_model is None:
            self._init_semantic_model()

        if not self.use_semantic_similarity:
            return None

        try:

            user_embedding = self.embedding_model.encode(user_input)

            similarities = []
            for question in candidate_questions:
                question_embedding = self.question_embeddings[question['key']]
                similarity = 1 - cosine(user_embedding, question_embedding)
                similarities.append((question, similarity))

            similarities.sort(key=lambda x: x[1], reverse=True)

            best_question, best_score = similarities[0]

            return best_question

        except Exception as e:
            print(f"[语义相似度] 计算失败: {e}")
            return None

    def get_total_score(self):
        total = sum([cat['score'] for cat in self.scores.values()])
        max_total = sum([cat['max_score'] for cat in self.scores.values()])
        return total, max_total

    def generate_report(self):
        total_score, max_score = self.get_total_score()

        if total_score >= 20:
            level = "认知功能正常"
            suggestion = "认知功能良好，继续保持！"
        elif total_score >= 15:
            level = "轻度认知障碍"
            suggestion = "建议多进行脑力活动，如阅读、下棋等，必要时咨询医生。"
        elif total_score >= 7:
            level = "中度认知障碍"
            suggestion = "建议尽快咨询专业医生，进行详细检查和评估。"
        else:
            level = "重度认知障碍"
            suggestion = "强烈建议立即就医，接受专业的医疗评估和治疗。"

        report = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_score': total_score,
            'max_score': max_score,
            'category_scores': self.scores,
            'level': level,
            'suggestion': suggestion,
            'answers': self.user_answers,
            'memory_words': self.memory_words
        }

        return report

    def save_report_to_db(self, user_id, db_manager):
        report = self.generate_report()

        if db_manager:
            try:
                result_id = db_manager.save_mmse_result(user_id, report)
                if result_id:
                    return True, report
                else:
                    return False, report
            except Exception as e:
                return False, report
        else:
            return False, report


    def _validate_day_of_week(self, user_input):
        correct_day = datetime.now().strftime('%A')
        day_map = {
            'Monday': ['一', '1'],
            'Tuesday': ['二', '2'],
            'Wednesday': ['三', '3'],
            'Thursday': ['四', '4'],
            'Friday': ['五', '5'],
            'Saturday': ['六', '6'],
            'Sunday': ['星期日', '星期天', '周日', '周天', '礼拜日', '礼拜天']
        }

        correct_answers = day_map.get(correct_day, [])

        is_correct = any(ans in user_input for ans in correct_answers)

        if not is_correct:
            pinyin_targets = {
                'Monday': ['一'],
                'Tuesday': ['二'],
                'Wednesday': ['三'],
                'Thursday': ['四'],
                'Friday': ['五'],
                'Saturday': ['六'],
                'Sunday': ['日', '天']
            }
            targets = pinyin_targets.get(correct_day, [])
            is_correct = pinyin_match(user_input, targets)
            if is_correct:
                print(f"[拼音匹配] 星期验证成功: {user_input}")

        score = 1 if is_correct else 0
        feedback = "对的！" if is_correct else "嗯，好的"
        return is_correct, score, feedback

    def _validate_date(self, user_input):
        correct_date = datetime.now().day

        date_expressions = {
            1: ['1', '一'],
            2: ['2', '二'],
            3: ['3', '三'],
            4: ['4', '四'],
            5: ['5', '五'],
            6: ['6', '六'],
            7: ['7', '七'],
            8: ['8', '八'],
            9: ['9', '九'],
            10: ['10', '十', '一零'],
            11: ['11', '十一', '一一'],
            12: ['12', '十二', '一二'],
            13: ['13', '十三', '一三'],
            14: ['14', '十四', '一四'],
            15: ['15', '十五', '一五'],
            16: ['16', '十六', '一六'],
            17: ['17', '十七', '一七'],
            18: ['18', '十八', '一八'],
            19: ['19', '十九', '一九'],
            20: ['20', '二十', '二零'],
            21: ['21', '二十一', '二一'],
            22: ['22', '二十二', '二二'],
            23: ['23', '二十三', '二三'],
            24: ['24', '二十四', '二四'],
            25: ['25', '二十五', '二五'],
            26: ['26', '二十六', '二六'],
            27: ['27', '二十七', '二七'],
            28: ['28', '二十八', '二八'],
            29: ['29', '二十九', '二九'],
            30: ['30', '三十', '三零'],
            31: ['31', '三十一', '三一']
        }

        correct_answers = date_expressions.get(correct_date, [])
        is_correct = any(ans in user_input for ans in correct_answers)

        if not is_correct:
            pinyin_targets = []
            for ans in correct_answers:
                if not ans.isdigit():
                    pinyin_targets.append(ans)

            is_correct = pinyin_match(user_input, pinyin_targets)
            if is_correct:
                print(f"[拼音匹配] 日期验证成功: {user_input}")

        score = 1 if is_correct else 0
        feedback = "没错！" if is_correct else "好的"
        return is_correct, score, feedback

    def _validate_month(self, user_input):
        correct_month = datetime.now().month
        month_names = {
            1: ['元月', '一', '1'],
            2: ['二', '2'],
            3: ['三', '3'],
            4: ['四', '4'],
            5: ['五', '5'],
            6: ['六', '6'],
            7: ['七', '7'],
            8: ['八', '8'],
            9: ['九', '9'],
            10: ['十', '10'],
            11: ['十一', '11'],
            12: ['十二', '12']
        }

        correct_answers = month_names.get(correct_month, [])
        is_correct = any(ans in user_input for ans in correct_answers)

        if not is_correct:
            pinyin_targets = []
            for ans in correct_answers:
                if not ans.isdigit():
                    pinyin_targets.append(ans)

            is_correct = pinyin_match(user_input, pinyin_targets)
            if is_correct:
                print(f"[拼音匹配] 月份验证成功: {user_input}")

        score = 1 if is_correct else 0
        feedback = "对！" if is_correct else "嗯"
        return is_correct, score, feedback

    def _validate_year(self, user_input):
        accepted_years = []

        is_correct = any(year in user_input for year in accepted_years)

        if not is_correct:
            pinyin_targets = []
            is_correct = pinyin_match(user_input, pinyin_targets)
            if is_correct:
                print(f"[拼音匹配] 年份验证成功: {user_input}")

        score = 1 if is_correct else 0
        feedback = "对的！" if is_correct else "好"
        return is_correct, score, feedback

    def _validate_season(self, user_input):
        month = datetime.now().month
        season_map = {
            '春': [3, 4, 5],
            '夏': [6, 7, 8],
            '秋': [9, 10, 11],
            '冬': [12, 1, 2]
        }

        correct_season = None
        for season, months in season_map.items():
            if month in months:
                correct_season = season
                break

        is_correct = correct_season and (correct_season in user_input)

        if not is_correct and correct_season:
            pinyin_targets = [correct_season]
            is_correct = pinyin_match(user_input, pinyin_targets)
            if is_correct:
                print(f"[拼音匹配] 季节验证成功: {user_input}")

        score = 1 if is_correct else 0
        feedback = "是的！" if is_correct else "嗯嗯"
        return is_correct, score, feedback

    def _validate_city(self, user_input):
        exact_variants = []
        is_correct = any(variant in user_input for variant in exact_variants)

        if not is_correct:
            pinyin_targets = []
            is_correct = pinyin_match(user_input, pinyin_targets)
            if is_correct:
                print(f"[拼音匹配] 城市验证成功: {user_input}")

        score = 1 if is_correct else 0
        feedback = "明白了！" if is_correct else "好的"
        return is_correct, score, feedback

    def _validate_district(self, user_input):
        exact_variants = []
        is_correct = any(variant in user_input for variant in exact_variants)

        if not is_correct:
            pinyin_targets = []
            is_correct = pinyin_match(user_input, pinyin_targets)
            if is_correct:
                print(f"[拼音匹配] 区验证成功: {user_input}")

        score = 1 if is_correct else 0
        feedback = "嗯！" if is_correct else "好"
        return is_correct, score, feedback

    def _validate_street(self, user_input):
        exact_variants = []
        is_correct = any(variant in user_input for variant in exact_variants)

        if not is_correct:
            pinyin_targets = []
            is_correct = pinyin_match(user_input, pinyin_targets)
            if is_correct:
                print(f"[拼音匹配] 街道验证成功: {user_input}")

        score = 1 if is_correct else 0
        feedback = "知道了！" if is_correct else "好的"
        return is_correct, score, feedback

    def _validate_location(self, user_input):
        exact_variants = []
        is_correct = any(variant in user_input for variant in exact_variants)

        if not is_correct:
            pinyin_targets = []
            is_correct = pinyin_match(user_input, pinyin_targets)
            if is_correct:
                print(f"[拼音匹配] 地点验证成功: {user_input}")

        score = 1 if is_correct else 0
        feedback = "原来如此！" if is_correct else "嗯"
        return is_correct, score, feedback

    def _validate_floor(self, user_input):
        exact_variants = []
        is_correct = any(variant in user_input for variant in exact_variants)

        if not is_correct:
            pinyin_targets = ['五']
            is_correct = pinyin_match(user_input, pinyin_targets)
            if is_correct:
                print(f"[拼音匹配] 楼层验证成功: {user_input}")

        score = 1 if is_correct else 0
        feedback = "我知道了！" if is_correct else "好"
        return is_correct, score, feedback

    def _validate_immediate_memory(self, user_input):
        score = 0
        matched_words = []

        word_variants = {
            '皮球': ['皮球', '皮秋', '皮丘', '皮求'],
            '国旗': ['国旗', '国其', '国奇', '国期'],
            '树木': ['树木', '树目', '树牧', '树墓']
        }

        for word in self.memory_words:
            variants = word_variants.get(word, [word])
            exact_match = any(variant in user_input for variant in variants)

            if exact_match:
                score += 1
                matched_words.append(word)
            else:
                if pinyin_match(user_input, [word]):
                    score += 1
                    matched_words.append(word)
                    print(f"[拼音匹配] 记忆词验证成功: {word}")

        is_correct = score == 3
        if score == 3:
            feedback = "很好！全部正确！"
        elif score > 0:
            feedback = f"不错，记住了{score}个！"
        else:
            feedback = "没关系，我们继续"

        self.memory_words_mentioned = True

        return is_correct, score, feedback

    def _validate_serial_sevens(self, user_input):
        correct_answers = ['93', '86', '79', '72', '65']

        score = 0

        for answer in correct_answers:
            if answer in user_input:
                score += 1

        score = min(score, 5)
        is_correct = score >= 3

        if score >= 4:
            feedback = "算得真快！"
        elif score >= 2:
            feedback = "不错！"
        else:
            feedback = "没关系，这个有点难"

        return is_correct, score, feedback

    def _validate_delayed_recall(self, user_input):
        if not self.memory_words_mentioned:
            return False, 0, "我们还没有做记忆测试呢"

        score = 0
        matched_words = []

        word_variants = {}

        for word in self.memory_words:
            variants = word_variants.get(word, [word])
            exact_match = any(variant in user_input for variant in variants)

            if exact_match:
                score += 1
                matched_words.append(word)
            else:
                if pinyin_match(user_input, [word]):
                    score += 1
                    matched_words.append(word)
                    print(f"[拼音匹配] 回忆词验证成功: {word}")

        is_correct = score == 3
        if score == 3:
            feedback = "太棒了！全部记住了！"
        elif score > 0:
            feedback = f"很好，还记得{score}个！"
        else:
            feedback = "没关系，记忆需要练习"

        return is_correct, score, feedback

    def _validate_repetition_1(self, user_input):
        target = "四十四只石狮子"
        similarity = self._calculate_similarity(user_input, target)
        is_correct = similarity > 0.7
        score = 1 if is_correct else 0
        feedback = "说得好！" if is_correct else "不错，这个确实有点绕口"
        return is_correct, score, feedback

    def _calculate_similarity(self, str1, str2):
        count = 0
        for char in str2:
            if char in str1:
                count += 1
        return count / len(str2) if len(str2) > 0 else 0
