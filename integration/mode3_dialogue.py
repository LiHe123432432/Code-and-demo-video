import os
import time
import queue
import threading
import re
import sounddevice as sd
import numpy as np
import torch
import transformers.utils.import_utils as import_utils
import whisper
import speech_synthesis
import json
import sys
import signal
import traceback
import requests
import random
from mmse_test import MMSETest
from langchain_openai import ChatOpenAI
from database import DatabaseManager
from opencc import OpenCC
from scipy.io.wavfile import write
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader

os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '0'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    if 'weights_only' in kwargs:
        del kwargs['weights_only']
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

try:

    _original_is_torch_greater_or_equal = import_utils.is_torch_greater_or_equal
    def _patched_is_torch_greater_or_equal(version, *args, **kwargs):
        if version == "2.6":
            return True
        return _original_is_torch_greater_or_equal(version, *args, **kwargs)
    import_utils.is_torch_greater_or_equal = _patched_is_torch_greater_or_equal

    def _patched_check_torch_load_is_safe():
        pass
    import_utils.check_torch_load_is_safe = _patched_check_torch_load_is_safe
except:
    pass

EMOTION_FILE = "current_emotion.json"

MMSE_PROGRESS_FILE = "mmse_progress.json"

system_running = True

mmse_test = None

mmse_rounds_since_last_question = 0
dialogue_round_counter = 0

def handle_stop_signal(signum, frame):
    global system_running, db_manager
    system_running = False

    try:
        if db_manager:
            try:
                db_manager.close()
            except:
                pass

        temp_files = ["temp_audio.mp3", "demo.mp3"]
        for temp_file in temp_files:
            try:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
            except:
                pass
    except:
        pass

    os._exit(0)

signal.signal(signal.SIGTERM, handle_stop_signal)
signal.signal(signal.SIGINT, handle_stop_signal)

db_manager = None
current_user_id = None
response_start_time = None

KNOWLEDGE_BASE_DIR = "knowledge_base"
PERSIST_DIR = "vector_db"
RAG_CACHE = {}
RAG_ENABLED = True
USE_CACHE = True

def initialize_vector_db():
    embed_device = "cuda" if torch.cuda.is_available() else "cpu"

    if not os.path.exists(PERSIST_DIR) or not os.listdir(PERSIST_DIR):
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
            separators=["\n\n", "\n", "(?<=。)", " ", ""]
        )

        loader = DirectoryLoader(
            KNOWLEDGE_BASE_DIR,
            glob="**/*.txt",
            loader_cls=TextLoader,
            show_progress=True
        )

        documents = loader.load()

        texts = text_splitter.split_documents(documents)
        embeddings = HuggingFaceEmbeddings(
            model_name="./bge-large-zh-v1.5",
            model_kwargs={'trust_remote_code': True, 'device': embed_device},
            encode_kwargs={'normalize_embeddings': True}
        )

        vector_db = Chroma.from_documents(
            documents=texts,
            embedding=embeddings,
            persist_directory=PERSIST_DIR
        )
    else:
        embeddings = HuggingFaceEmbeddings(
            model_name="./bge-large-zh-v1.5",
            model_kwargs={'trust_remote_code': True, 'device': embed_device},
            encode_kwargs={'normalize_embeddings': True}
        )
        vector_db = Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=embeddings
        )

    return vector_db

def retrieve_knowledge(query, vector_db):
    if USE_CACHE and query in RAG_CACHE:
        return RAG_CACHE[query]

    search_kwargs = {"k": 3}

    try:
        retrieved_docs = vector_db.similarity_search(query, **search_kwargs)

        context_text = "\n\n".join([f"来源 [{os.path.basename(doc.metadata.get('source', '未知'))}]: {doc.page_content}"
                                    for doc in retrieved_docs])

        if context_text:
            result = f"以下是与当前对话相关的知识片段:\n{context_text}"
        else:
            result = ""
    except Exception as e:
        print(f"[RAG] 检索错误: {e}")
        result = ""

    if USE_CACHE and result:
        RAG_CACHE[query] = result

    return result

def should_use_rag(user_input):
    trigger_words = []
    return any(word in user_input for word in trigger_words)

def read_emotion_file():
    try:
        with open(EMOTION_FILE, 'r') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def get_emotion_context(emotion_data):
    if not emotion_data:
        return ""

    emotion_map = {
        'Happy': "参与者看起来很开心，可以继续聊愉快的话题",
        'Sad': "参与者看起来有些伤心，请适当给予安慰和关心",
        'Angry': "参与者似乎有些生气，请保持耐心和温和的态度",
        'Fear': "参与者表现出恐惧，请安抚并提供安全感",
        'Surprise': "参与者感到惊讶，可以探索惊讶的原因",
        'Disgust': "参与者表现出厌恶，请避免相关话题",
        'Neutral': "参与者情绪平稳，可以继续当前话题"
    }

    dominant = emotion_data.get('dominant_emotion', 'Neutral')
    return emotion_map.get(dominant, "保持自然友好的交流")


def keep_only_chinese(text):
    pattern = r'[^\u4e00-\u9fa5\u3000-\u303f\uff00-\uffef0-9\s，。！？、；：""''（）《》+\-*/=]'
    cleaned = re.sub(pattern, '', text)

    cleaned = ' '.join(cleaned.split())

    return cleaned


def update_mmse_progress_file():
    global mmse_test

    if not mmse_test:
        return

    try:
        completed, total = mmse_test.get_completion_status()

        progress_data = {
            'completed': completed,
            'total': total,
            'test_completed': mmse_test.test_completed,
            'total_score': 0,
            'max_score': 22,
            'level': '未知'
        }

        if mmse_test.test_completed:
            total_score, max_score = mmse_test.get_total_score()
            progress_data['total_score'] = total_score
            progress_data['max_score'] = max_score

            if total_score >= 20:
                level = '认知功能正常'
            elif total_score >= 15:
                level = '轻度认知障碍'
            elif total_score >= 7:
                level = '中度认知障碍'
            else:
                level = '重度认知障碍'
            progress_data['level'] = level

        with open(MMSE_PROGRESS_FILE, 'w', encoding='utf-8') as f:
            json.dump(progress_data, f, ensure_ascii=False, indent=2)


    except Exception as e:
        print(f"[MMSE进度] 更新进度文件失败: {e}")


def extract_question_keywords(question_text):
    keywords = []

    if '星期' in question_text:
        keywords.extend(['星期', '周'])
    if '几号' in question_text or '多少号' in question_text:
        keywords.extend(['号', '日期'])
    if '几月' in question_text or '月份' in question_text:
        keywords.extend(['月'])
    if '哪一年' in question_text or '哪年' in question_text or '今年' in question_text:
        keywords.extend(['年'])
    if '季节' in question_text:
        keywords.extend(['季节', '春', '夏', '秋', '冬'])
    if '城市' in question_text:
        keywords.extend(['城市', '市'])
    if '区' in question_text:
        keywords.extend(['区'])
    if '街道' in question_text:
        keywords.extend(['街道', '镇', '街'])
    if '在家' in question_text or '地方' in question_text:
        keywords.extend(['家', '地方', '哪'])
    if '楼' in question_text or '层' in question_text:
        keywords.extend(['楼', '层', '楼层'])
    if '苹果' in question_text or '桌子' in question_text or '外套' in question_text:
        keywords.extend(['苹果', '桌子', '外套', '重复', '记住'])
    if '减7' in question_text or '100' in question_text:
        keywords.extend(['100', '减', '7'])
    if '记住的' in question_text or '三个词' in question_text:
        keywords.extend(['记住', '三个词', '刚才'])
    if '四十四' in question_text or '石狮子' in question_text:
        keywords.extend(['四十四', '石狮子'])
    if '天气' in question_text:
        keywords.extend(['天气'])

    return keywords


def verify_question_in_response(response_text, question_text, question_key=None):
    IMPERATIVE_QUESTIONS = ['immediate_recall', 'delayed_recall', 'repetition_1']

    keywords = extract_question_keywords(question_text)

    if not keywords:
        return True

    has_keyword = False
    for keyword in keywords:
        if keyword in response_text:
            has_keyword = True
            break

    if not has_keyword:
        return False

    if question_key in IMPERATIVE_QUESTIONS:
        return True

    question_markers = ['吗', '呢', '啊', '什么', '哪', '几', '多少', '怎么', '如何', '？', '?']
    has_question_marker = any(marker in response_text for marker in question_markers)

    if not has_question_marker:
        return False


    if '100' in question_text and '减' in question_text and '7' in question_text:
        if not ('100' in response_text and '减' in response_text and '7' in response_text):
            return False
        if '想试试' in response_text or '要不要试' in response_text:
            if response_text.index('100') > response_text.index('想试试' if '想试试' in response_text else '要不要试'):
                return False

    if '季节' in question_text:
        seasons = ['春天', '夏天', '秋天', '冬天', '春季', '夏季', '秋季', '冬季']
        for season in seasons:
            if season in response_text:
                season_index = response_text.index(season)
                text_after_season = response_text[season_index:season_index+20]
                if not any(marker in text_after_season for marker in question_markers):
                    return False

    if any(word in question_text for word in ['星期', '几号', '几月', '哪一年', '哪年']):
        time_question_words = ['几', '多少', '什么', '哪']
        if not any(word in response_text for word in time_question_words):
            return False

    if any(word in question_text for word in ['哪个城市', '哪个区', '哪个街道', '在家', '第几层']):
        location_question_words = ['哪', '几', '什么', '在哪']
        if not any(word in response_text for word in location_question_words):
            return False

    if '三个词' in question_text or '记住' in question_text:
        if not any(word in response_text for word in ['记', '重复', '说']):
            return False

    if '四十四' in question_text or '石狮子' in question_text:
        if not ('四十四' in response_text and '石狮子' in response_text):
            return False

    return True


def extract_user_context_keywords(user_input):
    keywords = []

    time_words = ['今天', '明天', '昨天', '现在', '刚才', '最近', '这会儿', '当前',
                  '早上', '中午', '下午', '晚上', '夜里', '时候', '时间', '日子']
    if any(word in user_input for word in time_words):
        keywords.extend(['时间', '日期'])

    week_words = ['星期', '周一', '周二', '周三', '周四', '周五', '周六', '周日', '周末', '工作日']
    if any(word in user_input for word in week_words):
        keywords.extend(['时间', '星期', '周'])

    if any(word in user_input for word in ['号', '几号', '日']):
        keywords.extend(['时间', '号', '日期'])

    month_words = ['月', '一月', '二月', '三月', '四月', '五月', '六月',
                   '七月', '八月', '九月', '十月', '十一月', '十二月']
    if any(word in user_input for word in month_words):
        keywords.extend(['时间', '月'])

    if any(word in user_input for word in ['年', '今年', '去年', '明年']):
        keywords.extend(['时间', '年'])

    season_words = ['春天', '夏天', '秋天', '冬天', '季节', '春', '夏', '秋', '冬', '天气']
    if any(word in user_input for word in season_words):
        keywords.extend(['时间', '季节', '天气'])

    location_words = ['在', '去', '来', '到', '从', '这里', '那里', '哪里', '地方', '位置']
    if any(word in user_input for word in location_words):
        keywords.extend(['地点', '位置'])

    city_words = ['市', '城市', '北京', '上海', '广州', '深圳', '杭州', '南京', '武汉', '成都']
    if any(word in user_input for word in city_words):
        keywords.extend(['地点', '城市', '市'])

    district_words = ['区', '朝阳', '海淀', '浦东', '天河', '西湖']
    if any(word in user_input for word in district_words):
        keywords.extend(['地点', '区'])

    street_words = ['街道', '镇', '街', '路', '巷', '胡同']
    if any(word in user_input for word in street_words):
        keywords.extend(['地点', '街道'])

    home_words = ['家', '办公室', '公司', '学校', '医院', '商场', '超市', '公园', '外面']
    if any(word in user_input for word in home_words):
        keywords.extend(['地点', '家', '地方'])

    floor_words = ['楼', '层', '楼层', '一楼', '二楼', '三楼', '四楼', '五楼', '六楼', '七楼', '八楼', '九楼', '十楼']
    if any(word in user_input for word in floor_words):
        keywords.extend(['地点', '楼', '层', '楼层'])

    memory_words = ['记得', '忘记', '想起', '回忆', '记住', '记性', '脑子']
    if any(word in user_input for word in memory_words):
        keywords.extend(['记忆', '回忆', '记住'])

    if any(char.isdigit() for char in user_input):
        keywords.extend(['数字'])
    if any(word in user_input for word in ['算', '加', '减', '乘', '除', '数学', '计算']):
        keywords.extend(['数字', '计算'])

    speak_words = ['说', '讲', '聊', '谈', '话', '语言', '口音']
    if any(word in user_input for word in speak_words):
        keywords.extend(['说话', '语言'])

    return list(set(keywords))



def calc_topic_match_score(user_keywords, available_questions):
    if not available_questions or not user_keywords:
        return 0.0

    max_match_score = 0.0

    for question in available_questions:
        question_tags = question.get('tags', [])
        if not question_tags:
            continue

        match_count = 0
        for keyword in user_keywords:
            if keyword in question_tags:
                match_count += 1

        match_score = match_count / len(question_tags)
        max_match_score = max(max_match_score, match_score)

    return max_match_score


def should_ask_mmse(interval, topic_match):
    TOPIC_THRESHOLD = 0.8

    if topic_match >= TOPIC_THRESHOLD:
        return True, 1.0, f"话题高度相关触发 (匹配度={topic_match:.2f})"

    interval_probability_map = {
        0: 0.0,
        1: 0.25,
        2: 0.5,
        3: 0.75
    }

    if interval >= 4:
        probability = 1.0
        reason = f"间隔{interval}轮，必定提问"
    else:
        probability = interval_probability_map.get(interval, 0.0)
        reason = f"间隔{interval}轮，概率{probability:.0%}"

    should_ask = (random.random() < probability)

    return should_ask, probability, reason



llm = ChatOpenAI(
    base_url=
    api_key=
    model=
    temperature=
)

device = "cuda" if torch.cuda.is_available() else "cpu"
whisper_model = whisper.load_model("medium", device=device)

opencc_converter = OpenCC('t2s')

try:
    if RAG_ENABLED:
        vector_db = initialize_vector_db()
    else:
        vector_db = None
except Exception as e:
    print(f"RAG初始化失败: {e}")
    RAG_ENABLED = False
    vector_db = None

input_queue = queue.Queue()
output_queue = queue.Queue()

FIRST_TIME_PROMPT_MODE3 =

RETURNING_USER_PROMPT_MODE3 =

messages = [
    {"role": "system", "content": FIRST_TIME_PROMPT_MODE3},
]

is_speaking = False
waiting_for_user = threading.Event()

SAMPLE_RATE = 44100
CHUNK_SIZE = 1024
SILENCE_THRESHOLD = 0.06
DEFAULT_SILENCE_DURATION = 1.0
MIN_VOICE_DURATION = 0.5
MAX_RECORDING_TIME = 20.0


def get_silence_duration_for_mmse():
    global mmse_test

    if not mmse_test or not mmse_test.is_test_in_progress():
        return DEFAULT_SILENCE_DURATION

    pending_question = mmse_test.get_pending_question()
    if not pending_question:
        return DEFAULT_SILENCE_DURATION

    question_key = pending_question.get('key', '')

    if question_key == 'serial_sevens':
        return 4.0
    elif question_key in ['immediate_recall', 'delayed_recall']:
        return 2.5
    elif question_key == 'repetition_1':
        return 2.0
    else:
        return 1.5


def get_max_recording_time_for_mmse():
    global mmse_test

    if not mmse_test or not mmse_test.is_test_in_progress():
        return MAX_RECORDING_TIME

    pending_question = mmse_test.get_pending_question()
    if not pending_question:
        return MAX_RECORDING_TIME

    question_key = pending_question.get('key', '')

    if question_key == 'serial_sevens':
        return 35.0
    else:
        return MAX_RECORDING_TIME


def get_whisper_context_for_mmse():
    global mmse_test

    if not mmse_test or not mmse_test.is_test_in_progress():
        return "以下是普通话的句子。"

    pending_question = mmse_test.get_pending_question()
    if not pending_question:
        return "以下是普通话的句子。"

    question_key = pending_question.get('key', '')

    context_map = {

    }

    context = context_map.get(question_key, "以下是普通话的句子。")
    return context


def speech_to_text():
    global system_running, response_start_time

    while system_running and not waiting_for_user.wait(timeout=0.5):
        continue

    if not system_running:
        return

    if is_speaking:
        time.sleep(0.5)
        if is_speaking:
            return

    current_silence_duration = get_silence_duration_for_mmse()

    current_max_recording_time = get_max_recording_time_for_mmse()

    if current_silence_duration > DEFAULT_SILENCE_DURATION:
        print(f"请说话...（MMSE问题，说完后保持安静{current_silence_duration}秒自动结束）")
    else:
        print(f"请说话...（说完后保持安静{current_silence_duration}秒自动结束）")

    audio_buffer = []
    silence_frames = 0
    voice_detected = False
    total_frames = 0
    text = None
    start_time = time.time()

    silence_frames_threshold = int(current_silence_duration * SAMPLE_RATE / CHUNK_SIZE)
    min_voice_frames = int(MIN_VOICE_DURATION * SAMPLE_RATE / CHUNK_SIZE)

    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, blocksize=CHUNK_SIZE) as stream:
            while system_running:
                audio_chunk, overflowed = stream.read(CHUNK_SIZE)
                if overflowed:
                    print("警告：音频缓冲区溢出")

                audio_energy = np.abs(audio_chunk).mean()

                if audio_energy > SILENCE_THRESHOLD:
                    voice_detected = True
                    silence_frames = 0
                else:
                    silence_frames += 1

                audio_buffer.append(audio_chunk)
                total_frames += 1

                elapsed_time = time.time() - start_time
                if elapsed_time > current_max_recording_time:
                    break

                if voice_detected and silence_frames > silence_frames_threshold and total_frames > min_voice_frames:
                    response_start_time = time.time()
                    break

        if not system_running:
            return

        audio_data = np.concatenate(audio_buffer, axis=0)

        temp_file = "temp_audio.mp3"
        write(temp_file, SAMPLE_RATE, audio_data.astype(np.float32))

        whisper_context = get_whisper_context_for_mmse()

        result = whisper_model.transcribe(
            temp_file,
            language='zh',
            initial_prompt=whisper_context
        )
        text = result["text"].strip()

        text = opencc_converter.convert(text)

        text = keep_only_chinese(text)

        if text:
            input_queue.put(text)
        else:
            print("未识别到语音，请再说一次。")

        os.remove(temp_file)

    except KeyboardInterrupt:
        print("\n已停止录音。")
    except Exception as e:
        print(f"录音过程中发生错误: {e}")
    finally:
        if text:
            waiting_for_user.clear()


def text_to_speech(text):
    global is_speaking

    if not text:
        return

    is_speaking = True
    waiting_for_user.clear()

    try:
        speech_synthesis.main(text)

        temp_tts_file = "demo.mp3"

        os.system(f"mpg123 {temp_tts_file}")

        time.sleep(0.3)

    except Exception as e:
        print(f"语音合成/播放错误: {e}")
    finally:
        is_speaking = False
        waiting_for_user.set()


def initiate_dialogue():
    global db_manager, current_user_id, mmse_test, mmse_rounds_since_last_question

    try:
        emotion_files = [EMOTION_FILE, "current_emotion.txt"]
        for emotion_file in emotion_files:
            if os.path.exists(emotion_file):
                os.remove(emotion_file)
    except Exception as e:
        print(f"[启动清理] ⚠ 删除旧情绪文件失败: {e}")

    try:
        if os.path.exists(MMSE_PROGRESS_FILE):
            os.remove(MMSE_PROGRESS_FILE)
    except Exception as e:
        print(f"[启动清理] ⚠ 删除旧MMSE进度文件失败: {e}")

    mmse_test.start_test(llm=llm)

    update_mmse_progress_file()

    is_first_time = True
    if db_manager and current_user_id:
        try:
            chat_count = db_manager.get_chat_history_count(current_user_id)
            is_first_time = (chat_count == 0)
        except Exception as e:
            print(f"[对话] 无法判断是否首次对话，默认为首次: {e}")
            is_first_time = True

    emotion_data = read_emotion_file()
    emotion_context = get_emotion_context(emotion_data)

    system_prompt = messages[0]["content"]
    system_prompt = system_prompt.replace("{emotion_context}", emotion_context)
    system_prompt = system_prompt.replace("{knowledge_context}", "")

    messages.append({"role": "user", "content": ""})

    initial_messages = [
        {"role": "system", "content": system_prompt}
    ]
    initial_messages.extend(messages[1:])

    global RAG_ENABLED
    rag_enabled_temp = RAG_ENABLED
    RAG_ENABLED = False

    response = llm.invoke(initial_messages)
    model_reply = response.content

    RAG_ENABLED = rag_enabled_temp

    messages.append({"role": "assistant", "content": model_reply})
    messages.pop(-2)

    mmse_rounds_since_last_question = 0

    if db_manager and current_user_id:
        try:
            db_manager.save_chat_message(current_user_id, 'assistant', model_reply)
        except Exception as e:
            print(f"[数据库] 保存初始对话失败: {e}")

    text_to_speech(model_reply)


def generate_response(user_input):
    global db_manager, current_user_id, mmse_test, mmse_rounds_since_last_question, dialogue_round_counter

    dialogue_round_counter += 1

    emotion_data = read_emotion_file()
    emotion_context = get_emotion_context(emotion_data)

    current_emotion = None
    if emotion_data:
        current_emotion = emotion_data.get('dominant_emotion', 'Neutral')

    mmse_in_progress = mmse_test and mmse_test.is_test_in_progress()

    knowledge_context = ""
    rag_active = False

    if RAG_ENABLED and vector_db and should_use_rag(user_input):
        start_time = time.time()
        knowledge_context = retrieve_knowledge(user_input, vector_db)
        raq_time = (time.time() - start_time) * 1000
        if knowledge_context:
            rag_active = True
        else:
            print(f"[RAG] 未找到相关信息 ({raq_time:.0f}ms)")


    pending_question = None
    if mmse_in_progress:
        pending_question = mmse_test.get_pending_question()
        if pending_question:
            is_correct, score, feedback = mmse_test.record_answer_by_key(pending_question['key'], user_input)

            completed, total = mmse_test.get_completion_status()

            update_mmse_progress_file()

            if mmse_test.test_completed:
                success, report = mmse_test.save_report_to_db(current_user_id, db_manager)
                if success:

                    update_mmse_progress_file()

    next_mmse_question = None
    should_ask_mmse_result = False

    if mmse_in_progress and not mmse_test.test_completed:
        mmse_rounds_since_last_question += 1


        user_keywords = extract_user_context_keywords(user_input)

        available_questions = []
        for q in mmse_test.questions:
            if q['key'] not in mmse_test.completed_question_keys:
                if q['key'] == 'delayed_recall' and not mmse_test.memory_words_mentioned:
                    continue
                available_questions.append(q)

        topic_match = calc_topic_match_score(user_keywords, available_questions)

        should_ask_mmse_result, probability, reason = should_ask_mmse(
            interval=mmse_rounds_since_last_question,
            topic_match=topic_match
        )


        if should_ask_mmse_result:
            next_mmse_question = mmse_test.get_next_available_question(user_keywords, user_input)

            if next_mmse_question:
                mmse_test.set_pending_question(next_mmse_question['key'])
                mmse_rounds_since_last_question = -1
            else:
                should_ask_mmse_result = False

    system_prompt = messages[0]["content"]
    system_prompt = system_prompt.replace("{emotion_context}", emotion_context)
    system_prompt = system_prompt.replace("{knowledge_context}", knowledge_context)

    if mmse_in_progress and mmse_test.test_completed:
        mmse_completion_context =
        system_prompt += "\n" + mmse_completion_context

    elif should_ask_mmse_result and next_mmse_question:
        mmse_question_context =
        system_prompt += mmse_question_context


    if not rag_active:
        system_prompt = "\n".join([line for line in system_prompt.split("\n")
                                   if "RAG" not in line and "知识库" not in line])

    current_messages = [
        {"role": "system", "content": system_prompt}
    ]
    current_messages.extend(messages[1:])
    current_messages.append({"role": "user", "content": user_input})

    start_time = time.time()

    response = llm.invoke(current_messages)
    model_reply = response.content.strip()

    if should_ask_mmse_result and next_mmse_question:
        if verify_question_in_response(model_reply, next_mmse_question['question'], next_mmse_question['key']):
            print(f"[MMSE] AI成功提出问题")
            print("AI回复:", model_reply)
        else:
            model_reply = model_reply.rstrip('。！？.,!?') + f"。对了，{next_mmse_question['question']}"
    else:
        print("AI回复:", model_reply)

    gen_time = (time.time() - start_time) * 1000
    print(f"响应生成耗时: {gen_time:.0f}ms")

    messages.append({"role": "user", "content": user_input})
    messages.append({"role": "assistant", "content": model_reply})

    if db_manager and current_user_id:
        try:
            db_manager.save_chat_message(current_user_id, 'user', user_input, current_emotion)
            db_manager.save_chat_message(current_user_id, 'assistant', model_reply)
        except Exception as e:
            print(f"[数据库] 保存对话记录失败: {e}")

    return model_reply


def dialogue_loop():
    global system_running
    waiting_for_user.set()

    while system_running:
        try:
            speech_to_text()

            if not system_running:
                break

            if not input_queue.empty():
                user_input = input_queue.get()

                if "再见" in user_input or "拜拜" in user_input:

                    farewell_response = "好的，再见！很高兴和你聊天。"

                    if db_manager and current_user_id:
                        try:
                            emotion_data = read_emotion_file()
                            user_emotion = None
                            if emotion_data:
                                user_emotion = emotion_data.get('dominant_emotion', 'Neutral')
                            db_manager.save_chat_message(current_user_id, 'user', user_input, user_emotion)
                            db_manager.save_chat_message(current_user_id, 'assistant', farewell_response)
                        except Exception as e:
                            print(f"[数据库] ✗ 保存告别对话失败: {e}")
                            traceback.print_exc()
                    else:
                        print(f"[数据库] 跳过保存 - db_manager={db_manager}, current_user_id={current_user_id}")

                    text_to_speech(farewell_response)

                    try:
                        flask_url =
                        response = requests.post(flask_url, timeout=5)
                        if response.status_code == 200:

                            try:
                                notify_url =
                                notify_response = requests.post(notify_url, timeout=5)
                                if notify_response.status_code == 200:
                                    print("[系统] ✓ WebSocket 通知已发送，前端将立即更新")
                                else:
                                    print(f"[系统] WebSocket 通知发送失败: {notify_response.status_code}")
                            except Exception as e:
                                print(f"[系统] WebSocket 通知发送失败: {e}")
                        else:
                            print(f"[系统] Flask 停止接口返回错误: {response.status_code}")
                    except Exception as e:
                        print(f"[系统] 调用 Flask 停止接口失败: {e}")

                    system_running = False
                    break

                response = generate_response(user_input)

                response_end_time = time.time()
                response_time = response_end_time - response_start_time
                print(f"[响应时间] {response_time:.2f}秒")

                if db_manager and current_user_id:
                    try:
                        db_manager.execute_update(
                            "UPDATE chat_history SET response_time = %s WHERE user_id = %s AND role = 'assistant' ORDER BY id DESC LIMIT 1",
                            (response_time, current_user_id)
                        )
                    except Exception as e:
                        print(f"[数据库] 保存响应时间失败: {e}")

                text_to_speech(response)

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"发生错误: {e}")
            break


def initialize_database(user_id):
    global db_manager, current_user_id, messages, mmse_test

    current_user_id = user_id
    db_manager = DatabaseManager()

    mmse_test = MMSETest()

    if not db_manager.connect():
        db_manager = None
        return False


    try:
        chat_count = db_manager.get_chat_history_count(user_id)

        if chat_count > 0:
            messages[0]["content"] = RETURNING_USER_PROMPT_MODE3

            history_text = db_manager.format_history_for_llm(user_id, limit=10)
            if history_text:
                messages[0]["content"] = messages[0]["content"] + "\n\n" + history_text
        else:
            messages[0]["content"] = FIRST_TIME_PROMPT_MODE3

        return True

    except Exception as e:
        print(f"[数据库] 加载历史记录失败: {e}")
        return False


if __name__ == "__main__":
    user_id = None
    if len(sys.argv) > 1:
        try:
            user_id = int(sys.argv[1])
            initialize_database(user_id)
        except ValueError:
            mmse_test = MMSETest()
    else:
        mmse_test = MMSETest()

    initiate_dialogue()
    dialogue_loop()

    if db_manager:
        db_manager.close()
