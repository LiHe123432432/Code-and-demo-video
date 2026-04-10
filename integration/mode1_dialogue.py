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

system_running = True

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

    print("对话系统已停止", flush=True)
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
        print("RAG向量数据库创建完成")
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

FIRST_TIME_PROMPT =

RETURNING_USER_PROMPT =

messages = [
    {"role": "system", "content": FIRST_TIME_PROMPT},
]

is_speaking = False
waiting_for_user = threading.Event()

SAMPLE_RATE = 44100
CHUNK_SIZE = 1024
SILENCE_THRESHOLD = 0.06
SILENCE_DURATION = 1.0
MIN_VOICE_DURATION = 0.5
MAX_RECORDING_TIME = 20.0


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


    audio_buffer = []
    silence_frames = 0
    voice_detected = False
    total_frames = 0
    text = None
    start_time = time.time()

    silence_frames_threshold = int(SILENCE_DURATION * SAMPLE_RATE / CHUNK_SIZE)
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
                if elapsed_time > MAX_RECORDING_TIME:
                    break

                if voice_detected and silence_frames > silence_frames_threshold and total_frames > min_voice_frames:
                    response_start_time = time.time()
                    break

        if not system_running:
            return

        audio_data = np.concatenate(audio_buffer, axis=0)

        temp_file = "temp_audio.mp3"
        write(temp_file, SAMPLE_RATE, audio_data.astype(np.float32))

        result = whisper_model.transcribe(
            temp_file,
            language='zh',
            initial_prompt="以下是普通话的句子。"
        )
        text = result["text"].strip()

        text = opencc_converter.convert(text)

        text = keep_only_chinese(text)

        if text:
            input_queue.put(text)
            print(f"你说: {text}")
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

        temp_tts_file =

        os.system(f"mpg123 {temp_tts_file}")

        time.sleep(0.3)

    except Exception as e:
        print(f"语音合成/播放错误: {e}")
    finally:
        is_speaking = False
        waiting_for_user.set()

def initiate_dialogue():
    global db_manager, current_user_id

    try:
        emotion_files = [EMOTION_FILE, "current_emotion.txt"]
        for emotion_file in emotion_files:
            if os.path.exists(emotion_file):
                os.remove(emotion_file)
    except Exception as e:
        print(f"[启动清理] ⚠ 删除旧情绪文件失败: {e}")

    messages.append({"role": "user", "content": ""})

    global RAG_ENABLED
    rag_enabled_temp = RAG_ENABLED
    RAG_ENABLED = False

    response = llm.invoke(messages)
    model_reply = response.content
    messages.append({"role": "assistant", "content": model_reply})

    messages.pop(-2)

    RAG_ENABLED = rag_enabled_temp

    if db_manager and current_user_id:
        try:
            db_manager.save_chat_message(current_user_id, 'assistant', model_reply)
        except Exception as e:
            print(f"[数据库] 保存初始对话失败: {e}")

    text_to_speech(model_reply)

def generate_response(user_input):
    global db_manager, current_user_id

    emotion_data = read_emotion_file()
    emotion_context = get_emotion_context(emotion_data)

    current_emotion = None
    if emotion_data:
        current_emotion = emotion_data.get('dominant_emotion', 'Neutral')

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

    system_prompt = messages[0]["content"]
    system_prompt = system_prompt.replace("{emotion_context}", emotion_context)
    system_prompt = system_prompt.replace("{knowledge_context}", knowledge_context)

    if not rag_active:
        system_prompt = "\n".join([line for line in system_prompt.split("\n")
                                   if "RAG" not in line and "知识库" not in line])

    rag_messages = [
        {"role": "system", "content": system_prompt}
    ]
    rag_messages.extend(messages[1:])
    rag_messages.append({"role": "user", "content": user_input})

    start_time = time.time()
    response = llm.invoke(rag_messages)
    model_reply = response.content.strip()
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
                            print("[系统] ✓ Flask 停止接口调用成功")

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
                        print("[系统] 将继续执行本地退出流程")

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
    global db_manager, current_user_id, messages

    current_user_id = user_id
    db_manager = DatabaseManager()

    if not db_manager.connect():
        db_manager = None
        return False

    print(f"[数据库] 已连接，用户ID: {user_id}")

    try:
        chat_count = db_manager.get_chat_history_count(user_id)

        if chat_count > 0:
            messages[0]["content"] = RETURNING_USER_PROMPT

            history_text = db_manager.format_history_for_llm(user_id, limit=80)
            if history_text:
                messages[0]["content"] = messages[0]["content"] + "\n\n" + history_text
        else:
            messages[0]["content"] = FIRST_TIME_PROMPT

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
            print("警告：用户ID参数无效，将在无数据库模式下运行")
    else:
        print("未提供用户ID，将在无数据库模式下运行")

    initiate_dialogue()
    dialogue_loop()

    if db_manager:
        db_manager.close()