from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify, Response
from flask_socketio import SocketIO, emit
import subprocess
import os
import signal
import time
import json
import logging
import threading
import traceback
from database import DatabaseManager, initialize_database
from config import FLASK_CONFIG, DIALOGUE_CONFIG
from inference import start_detection_service, stop_detection_service, get_detection_service

app = Flask(__name__)
app.secret_key = FLASK_CONFIG['SECRET_KEY']

class NoHTTPRequestLogFilter(logging.Filter):
    def filter(self, record):
        message = record.getMessage()
        http_methods = ['"GET ', '"POST ', '"PUT ', '"DELETE ', '"PATCH ', '"HEAD ', '"OPTIONS ']
        return not any(method in message for method in http_methods)

log = logging.getLogger('werkzeug')
log.addFilter(NoHTTPRequestLogFilter())

socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading', logger=False, engineio_logger=False)

dialogue_process = None
emotion_detection_running = False
tracking_process = None
body_viewer_service_process = None
current_mode = None
frontend_update_needed = False
mmse_progress_file = "mmse_progress.json"

BODY_TRACKING_IMAGE_PATH = "/tmp/body_tracking_latest.jpg"

try:
    if initialize_database():
    else:
except Exception as e:


@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('dialogue'))
    return redirect(url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        if not username or not password:
            flash('请输入用户名和密码 / Please enter username and password', 'error')
            return render_template('login.html')

        db = DatabaseManager()
        try:
            if not db.connect():
                flash('数据库连接失败，请确保MySQL服务正在运行 / Database connection failed, please ensure MySQL service is running', 'error')
                return render_template('login.html')

            user = db.verify_user(username, password)
            if user:
                session['user_id'] = user['id']
                session['username'] = user['username']
                session['show_instructions'] = True  # 设置标志，表示需要显示使用说明
                db.update_last_login(user['id'])
                db.close()
                flash(f'欢迎回来 Welcome back，{username}！', 'success')
                return redirect(url_for('dialogue'))
            else:
                # 登录失败
                db.close()
                flash('用户名或密码错误 / Username or password incorrect', 'error')
                return render_template('login.html')

        except Exception as e:
            if db and db.connection:
                db.close()
            flash(f'登录过程出错: {str(e)}', 'error')
            return render_template('login.html')

    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')

        if not username or not password or not confirm_password:
            flash('请填写所有字段 / Please fill in all fields', 'error')
            return render_template('register.html')

        if len(username) < 2 or len(username) > 20:
            flash('用户名长度应在2-20个字符之间 / Username length should be between 2-20 characters', 'error')
            return render_template('register.html')

        if len(password) < 6:
            flash('密码长度至少为6个字符 / Password must be at least 6 characters', 'error')
            return render_template('register.html')

        if password != confirm_password:
            flash('两次输入的密码不一致 / Passwords do not match', 'error')
            return render_template('register.html')

        db = DatabaseManager()
        try:
            if not db.connect():
                flash('数据库连接失败，请确保MySQL服务正在运行 / Database connection failed, please ensure MySQL service is running', 'error')
                return render_template('register.html')

            existing_user = db.get_user_by_username(username)
            if existing_user:
                db.close()
                flash('用户名已存在，请选择其他用户名 / Username already exists, please choose another', 'error')
                return render_template('register.html')

            user_id = db.create_user(username, password)
            db.close()

            if user_id:
                flash('注册成功！请登录 / Registration successful! Please login', 'success')
                return redirect(url_for('login'))
            else:
                flash('注册失败，请重试 / Registration failed, please try again', 'error')
                return render_template('register.html')

        except Exception as e:
            if db and db.connection:
                db.close()
            flash(f'注册过程出错: {str(e)}', 'error')
            return render_template('register.html')

    return render_template('register.html')


@app.route('/dialogue')
def dialogue():
    if 'user_id' not in session:
        flash('请先登录 / Please login first', 'error')
        return redirect(url_for('login'))

    user_id = session['user_id']
    username = session['username']

    show_instructions = session.pop('show_instructions', False)

    is_first_time = True
    try:
        db = DatabaseManager()
        if db.connect():
            chat_count = db.get_chat_history_count(user_id)
            db.close()
            is_first_time = chat_count == 0
        else:
            flash('数据库连接失败，部分功能可能受限 / Database connection failed, some features may be limited', 'error')
    except Exception as e:
        flash('获取历史记录失败，将以首次对话模式启动 / Failed to retrieve history, will start in first-time mode', 'error')

    return render_template('dialogue.html',
                           username=username,
                           is_first_time=is_first_time,
                           show_instructions=show_instructions)


def generate_video_frames():
    global current_mode
    while True:
        frame = None

        if current_mode == 'mode2':
            try:
                if os.path.exists(BODY_TRACKING_IMAGE_PATH):
                    with open(BODY_TRACKING_IMAGE_PATH, 'rb') as f:
                        frame = f.read()
            except Exception as e:
                pass
        else:
            service = get_detection_service()
            if service:
                frame = service.get_frame()

        if frame:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

        time.sleep(0.03)


@app.route('/video_feed')
def video_feed():
    return Response(generate_video_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/start_emotion_detection', methods=['POST'])
def start_emotion_detection():
    global emotion_detection_running

    if 'user_id' not in session:
        return jsonify({'success': False, 'message': '未登录'}), 401

    if emotion_detection_running:
        return jsonify({'success': False, 'message': '情绪检测已在运行中'})

    try:
        if start_detection_service():
            emotion_detection_running = True
            return jsonify({
                'success': True,
                'message': '情绪检测已启动'
            })
        else:
            return jsonify({
                'success': False,
                'message': '情绪检测启动失败'
            }), 500
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'启动失败: {str(e)}'
        }), 500


@app.route('/stop_emotion_detection', methods=['POST'])
def stop_emotion_detection():
    global emotion_detection_running

    if 'user_id' not in session:
        return jsonify({'success': False, 'message': '未登录'}), 401

    if not emotion_detection_running:
        return jsonify({'success': False, 'message': '情绪检测未在运行'})

    try:
        stop_detection_service()
        emotion_detection_running = False
        return jsonify({'success': True, 'message': '情绪检测已停止'})
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'停止失败: {str(e)}'
        }), 500


@app.route('/start_dialogue', methods=['POST'])
def start_dialogue():
    global dialogue_process, emotion_detection_running, current_mode

    if 'user_id' not in session:
        return jsonify({'success': False, 'message': '未登录'}), 401

    user_id = session['user_id']

    if dialogue_process and dialogue_process.poll() is None:
        return jsonify({'success': False, 'message': '对话系统已在运行中'})

    try:
        if not emotion_detection_running:
            if start_detection_service():
                emotion_detection_running = True
            else:
                return jsonify({
                    'success': False,
                    'message': '情绪检测启动失败'
                }), 500

        time.sleep(2)

        python_interpreter = DIALOGUE_CONFIG['python_interpreter']
        main_script = DIALOGUE_CONFIG['main_script_path']

        dialogue_process = subprocess.Popen(
            [python_interpreter, main_script, str(user_id)],
            cwd=os.path.dirname(main_script),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )

        current_mode = 'mode1'
        print("✓ 模式一对话系统已启动")

        return jsonify({
            'success': True,
            'message': '模式一对话系统和情绪检测已启动',
            'pid': dialogue_process.pid
        })
    except Exception as e:
        if emotion_detection_running:
            stop_detection_service()
            emotion_detection_running = False
        return jsonify({
            'success': False,
            'message': f'启动失败: {str(e)}'
        }), 500


@app.route('/start_dialogue_mode2', methods=['POST'])
def start_dialogue_mode2():
    global dialogue_process, tracking_process, body_viewer_service_process, current_mode

    if 'user_id' not in session:
        return jsonify({'success': False, 'message': '未登录'}), 401

    user_id = session['user_id']

    if dialogue_process and dialogue_process.poll() is None:
        return jsonify({'success': False, 'message': '对话系统已在运行中'})

    try:
        tracking_script = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'tracking', 'body_tracking_isolated.py')
        tracking_process = subprocess.Popen(
            ['python3', tracking_script],
            cwd=os.path.dirname(tracking_script),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True
        )

        current_mode = 'mode2'

        def delayed_start_services():
            global dialogue_process, body_viewer_service_process

            try:
                script_dir = os.path.dirname(DIALOGUE_CONFIG['main_script_path'])
                service_script = os.path.join(os.path.dirname(script_dir), 'tracking', 'body_viewer_service.py')

                service_cmd =
                body_viewer_service_process = subprocess.Popen(
                    service_cmd,
                    shell=True,
                    executable='/bin/bash',
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    start_new_session=True
                )


                image_ready = False
                start_wait_time = time.time()

                for i in range(60):
                    if os.path.exists(BODY_TRACKING_IMAGE_PATH):
                        file_size = os.path.getsize(BODY_TRACKING_IMAGE_PATH)
                        if file_size > 1000:
                            elapsed = time.time() - start_wait_time
                            image_ready = True
                            try:
                                socketio.emit('body_tracking_ready', {
                                    'ready': True,
                                    'message': '骨骼跟踪图像已就绪'
                                })
                            except Exception as emit_error:
                                traceback.print_exc()
                            break

                    if (i + 1) % 5 == 0:

                    time.sleep(1)

                if not image_ready:
                    elapsed = time.time() - start_wait_time

                time.sleep(10)

                python_interpreter = DIALOGUE_CONFIG['python_interpreter']
                mode2_script = os.path.join(script_dir, 'mode2_dialogue.py')

                dialogue_process = subprocess.Popen(
                    [python_interpreter, mode2_script, str(user_id)],
                    cwd=script_dir,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE
                )

            except Exception as e:
                print(f"[后台线程] ✗ 启动后续服务失败: {e}")
                traceback.print_exc()

        threading.Thread(target=delayed_start_services, daemon=True).start()

        return jsonify({
            'success': True,
            'message': '模式二系统启动中（跟随系统已启动，图像和对话服务将在后台初始化）',
            'pid': tracking_process.pid
        })

    except Exception as e:
        if tracking_process and tracking_process.poll() is None:
            try:
                pgid = os.getpgid(tracking_process.pid)
                os.killpg(pgid, signal.SIGKILL)
                tracking_process.wait(timeout=3)
            except:
                try:
                    tracking_process.kill()
                except:
                    pass
            finally:
                tracking_process = None

        return jsonify({
            'success': False,
            'message': f'启动失败: {str(e)}'
        }), 500


@app.route('/start_dialogue_mode3', methods=['POST'])
def start_dialogue_mode3():
    global dialogue_process, emotion_detection_running, current_mode

    if 'user_id' not in session:
        return jsonify({'success': False, 'message': '未登录'}), 401

    user_id = session['user_id']

    if dialogue_process and dialogue_process.poll() is None:
        return jsonify({'success': False, 'message': '对话系统已在运行中'})

    try:
        try:
            script_dir = os.path.dirname(DIALOGUE_CONFIG['main_script_path'])
            mmse_progress_file_path = os.path.join(script_dir, 'mmse_progress.json')
            if os.path.exists(mmse_progress_file_path):
                os.remove(mmse_progress_file_path)
        except Exception as e:

        if not emotion_detection_running:
            if start_detection_service():
                emotion_detection_running = True
            else:
                return jsonify({
                    'success': False,
                    'message': '情绪检测启动失败'
                }), 500

        time.sleep(2)

        python_interpreter = DIALOGUE_CONFIG['python_interpreter']
        script_dir = os.path.dirname(DIALOGUE_CONFIG['main_script_path'])
        mode3_script = os.path.join(script_dir, 'mode3_dialogue.py')

        dialogue_process = subprocess.Popen(
            [python_interpreter, mode3_script, str(user_id)],
            cwd=script_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )

        current_mode = 'mode3'

        return jsonify({
            'success': True,
            'message': '模式三对话系统和情绪检测已启动（MMSE测量模式）',
            'pid': dialogue_process.pid
        })
    except Exception as e:
        if emotion_detection_running:
            stop_detection_service()
            emotion_detection_running = False
        return jsonify({
            'success': False,
            'message': f'启动失败: {str(e)}'
        }), 500


@app.route('/stop_dialogue', methods=['POST'])
def stop_dialogue():
    global dialogue_process, emotion_detection_running, tracking_process, body_viewer_service_process, current_mode

    if 'user_id' not in session:
        return jsonify({'success': False, 'message': '未登录'}), 401

    dialogue_stopped = False
    if dialogue_process and dialogue_process.poll() is None:
        pid = dialogue_process.pid
        try:
            print(f"发送 SIGTERM 信号到进程 {pid}")
            os.kill(pid, signal.SIGTERM)
            dialogue_process.wait(timeout=2)
            dialogue_stopped = True
        except subprocess.TimeoutExpired:
            print(f"进程 {pid} 在2秒内未响应，强制终止...")
            try:
                dialogue_process.kill()
                dialogue_process.wait(timeout=3)
                dialogue_stopped = True
            except Exception as e2:
        except Exception as e:
            try:
                dialogue_process.kill()
                dialogue_process.wait(timeout=3)
                dialogue_stopped = True
            except Exception as e2:
        finally:
            dialogue_process = None

    emotion_stopped = False
    tracking_stopped = False

    if current_mode == 'mode1' or current_mode == 'mode3':
        if emotion_detection_running:
            try:
                stop_detection_service()
                emotion_detection_running = False
                emotion_stopped = True

                try:
                    script_dir = os.path.dirname(DIALOGUE_CONFIG['main_script_path'])
                    emotion_files = [
                        os.path.join(script_dir, 'current_emotion.json'),
                        os.path.join(script_dir, 'current_emotion.txt')
                    ]
                    for emotion_file in emotion_files:
                        if os.path.exists(emotion_file):
                            os.remove(emotion_file)
                        else:
                            print(f"⚠ 情绪文件不存在: {emotion_file}")
                except Exception as e:
                    print(f"⚠ 删除情绪文件失败: {str(e)}")
            except Exception as e:
                print(f"✗ 情绪检测停止失败: {str(e)}")
    elif current_mode == 'mode2':

        if body_viewer_service_process and body_viewer_service_process.poll() is None:
            try:
                body_viewer_service_process.terminate()
                body_viewer_service_process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                body_viewer_service_process.kill()
                body_viewer_service_process.wait(timeout=2)
            except Exception as e:
                print(f"✗ 骨骼跟踪图像服务停止失败: {str(e)}")
            finally:
                body_viewer_service_process = None
                try:
                    if os.path.exists(BODY_TRACKING_IMAGE_PATH):
                        os.remove(BODY_TRACKING_IMAGE_PATH)
                except Exception as e:
                    print(f"⚠ 删除共享图像文件失败: {str(e)}")

        if tracking_process and tracking_process.poll() is None:
            try:
                tracking_pid = tracking_process.pid

                try:
                    pgid = os.getpgid(tracking_pid)
                    os.killpg(pgid, signal.SIGTERM)
                except Exception as e:
                    print(f"进程组终止失败: {str(e)}")

                try:
                    tracking_process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    print("主进程未在2秒内退出")


                subprocess.run(['pkill', '-TERM', '-f', 'body_tracking_isolated.py'],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                subprocess.run(['pkill', '-TERM', '-f', 'bodyfollow.launch.py'],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                subprocess.run(['pkill', '-TERM', '-f', 'body_viewer_service.py'],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                time.sleep(1)

                subprocess.run(['pkill', '-KILL', '-f', 'body_tracking_isolated.py'],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                subprocess.run(['pkill', '-KILL', '-f', 'bodyfollow.launch.py'],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                subprocess.run(['pkill', '-KILL', '-f', 'body_viewer_service.py'],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                tracking_stopped = True

            except Exception as e:
                print(f"✗ 跟随系统停止失败: {str(e)}")
                try:
                    tracking_process.kill()
                    tracking_process.wait(timeout=2)
                    tracking_stopped = True
                except Exception:
                    pass
            finally:
                tracking_process = None

    current_mode = None

    if dialogue_stopped or emotion_stopped or tracking_stopped:
        message = []
        if dialogue_stopped:
            message.append('对话系统')
        if emotion_stopped:
            message.append('情绪检测')
        if tracking_stopped:
            message.append('跟随系统')
        return jsonify({

            'success': True,
            'message': f'{"/".join(message)}已停止'
        })
    else:
        return jsonify({'success': False, 'message': '未找到运行中的服务'})


@app.route('/check_system_status', methods=['GET'])
def check_system_status():
    global dialogue_process, emotion_detection_running, tracking_process, body_viewer_service_process, current_mode

    dialogue_running = dialogue_process is not None and dialogue_process.poll() is None

    emotion_running = emotion_detection_running

    tracking_running = tracking_process is not None and tracking_process.poll() is None

    body_viewer_service_running = body_viewer_service_process is not None and body_viewer_service_process.poll() is None

    shared_image_exists = os.path.exists(BODY_TRACKING_IMAGE_PATH)

    if current_mode == 'mode2':
        basic_running = tracking_running or dialogue_running
        image_ready = False
        if os.path.exists(BODY_TRACKING_IMAGE_PATH):
            try:
                image_size = os.path.getsize(BODY_TRACKING_IMAGE_PATH)
                image_ready = image_size > 1000
            except:
                pass
        system_running = basic_running
    else:
        system_running = dialogue_running
        image_ready = emotion_running

    return jsonify({
        'dialogue_running': dialogue_running,
        'emotion_running': emotion_running,
        'tracking_running': tracking_running,
        'body_viewer_service_running': body_viewer_service_running,
        'shared_image_exists': shared_image_exists,
        'image_ready': image_ready,
        'current_mode': current_mode,
        'system_running': system_running
    })


@app.route('/set_update_flag', methods=['POST'])
def set_update_flag():
    global frontend_update_needed
    frontend_update_needed = True
    return jsonify({'success': True, 'message': '更新标志已设置'})


@app.route('/get_mmse_progress', methods=['GET'])
def get_mmse_progress():
    global mmse_progress_file, current_mode

    if current_mode != 'mode3':
        return jsonify({
            'success': False,
            'message': '当前不是模式三'
        })

    try:
        script_dir = os.path.dirname(DIALOGUE_CONFIG['main_script_path'])
        progress_file_path = os.path.join(script_dir, mmse_progress_file)

        if os.path.exists(progress_file_path):
            with open(progress_file_path, 'r', encoding='utf-8') as f:
                progress_data = json.load(f)

            return jsonify({
                'success': True,
                'completed': progress_data.get('completed', 0),
                'total': progress_data.get('total', 14),
                'test_completed': progress_data.get('test_completed', False),
                'total_score': progress_data.get('total_score', 0),
                'max_score': progress_data.get('max_score', 22),
                'level': progress_data.get('level', '未知')
            })
        else:
            return jsonify({
                'success': True,
                'completed': 0,
                'total': 14,
                'test_completed': False,
                'total_score': 0,
                'max_score': 22,
                'level': '未知'
            })
    except Exception as e:
        print(f"[MMSE进度] 读取进度文件失败: {e}")
        return jsonify({
            'success': False,
            'message': f'读取进度失败: {str(e)}'
        })


@app.route('/check_update_flag', methods=['GET'])
def check_update_flag():
    global frontend_update_needed
    return jsonify({'update_needed': frontend_update_needed})


@app.route('/clear_update_flag', methods=['POST'])
def clear_update_flag():
    global frontend_update_needed
    frontend_update_needed = False
    return jsonify({'success': True, 'message': '更新标志已清除'})


@socketio.on('connect')
def handle_connect():
    print(f"[WebSocket] 前端已连接 (Session ID: {request.sid})")
    emit('connection_response', {'message': '已连接到服务器'})


@socketio.on('disconnect')
def handle_disconnect():
    print(f"[WebSocket] 前端已断开 (Session ID: {request.sid})")


@app.route('/notify_system_stopped', methods=['POST'])
def notify_system_stopped():
    print("[WebSocket] 收到系统停止通知，正在推送给前端...")
    socketio.emit('system_stopped', {
        'message': '系统已停止',
        'timestamp': time.time()
    })
    print("[WebSocket] ✓ 已推送系统停止消息给所有连接的前端")
    return jsonify({'success': True, 'message': 'WebSocket 消息已推送'})


@app.route('/chat_history')
def chat_history():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    user_id = session['user_id']
    history = []

    try:
        db = DatabaseManager()
        if db.connect():
            history = db.get_user_chat_history(user_id, limit=100)
            db.close()
        else:
            flash('数据库连接失败，无法加载历史记录 / Database connection failed, unable to load history', 'error')
    except Exception as e:
        print(f"加载历史记录错误: {e}")
        flash(f'加载历史记录失败: {str(e)}', 'error')

    return render_template('chat_history.html',
                           username=session['username'],
                           history=history)


@app.route('/mmse_history')
def mmse_history():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    user_id = session['user_id']
    mmse_records = []

    try:
        db = DatabaseManager()
        if db.connect():
            records = db.get_user_mmse_results(user_id, limit=50)

            for record in records:
                record['category_scores'] = {
                    '定向力': {
                        'score': record.get('orientation_score', 0),
                        'max_score': record.get('orientation_max', 10)
                    },
                    '记忆力': {
                        'score': record.get('memory_score', 0),
                        'max_score': record.get('memory_max', 3)
                    },
                    '注意力和计算力': {
                        'score': record.get('attention_score', 0),
                        'max_score': record.get('attention_max', 5)
                    },
                    '回忆能力': {
                        'score': record.get('recall_score', 0),
                        'max_score': record.get('recall_max', 3)
                    },
                    '复述能力': {
                        'score': record.get('repetition_score', 0),
                        'max_score': record.get('repetition_max', 1)
                    }
                }

            mmse_records = records
            db.close()
        else:
            flash('数据库连接失败，无法加载MMSE记录 / Database connection failed, unable to load MMSE records', 'error')
    except Exception as e:
        traceback.print_exc()
        flash(f'加载MMSE记录失败: {str(e)}', 'error')

    return render_template('mmse_history.html',
                           username=session['username'],
                           mmse_records=mmse_records)


@app.route('/get_mmse_category_details/<int:record_id>/<category>')
def get_mmse_category_details(record_id, category):
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': '未登录'}), 401

    try:
        db = DatabaseManager()
        if not db.connect():
            return jsonify({'success': False, 'message': '数据库连接失败'}), 500

        record = db.get_mmse_result_by_id(record_id)
        if not record:
            db.close()
            return jsonify({'success': False, 'message': '记录不存在'}), 404

        if record['user_id'] != session['user_id']:
            db.close()
            return jsonify({'success': False, 'message': '无权访问'}), 403

        answers_json = record.get('answers_json')
        if not answers_json:
            db.close()
            return jsonify({'success': False, 'message': '无答案数据'}), 404

        answers = json.loads(answers_json)

        category_mapping = {
            '定向力': ['year', 'season', 'month', 'date', 'day_of_week',
                      'city', 'district', 'street', 'location', 'floor'],
            '记忆力': ['immediate_recall'],
            '注意力和计算力': ['serial_sevens'],
            '回忆能力': ['delayed_recall'],
            '复述能力': ['repetition_1']
        }

        question_keys = category_mapping.get(category, [])
        qa_list = []

        for key in question_keys:
            if key in answers:
                answer_data = answers[key]
                qa_list.append({
                    'question': answer_data.get('question', ''),
                    'answer': answer_data.get('answer', ''),
                    'correct': answer_data.get('correct', False),
                    'score': answer_data.get('score', 0)
                })

        db.close()

        return jsonify({
            'success': True,
            'category': category,
            'qa_list': qa_list
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'message': f'获取详情失败: {str(e)}'}), 500


@app.route('/logout')
def logout():
    global dialogue_process, emotion_detection_running, tracking_process, body_viewer_service_process

    if dialogue_process and dialogue_process.poll() is None:
        try:
            os.kill(dialogue_process.pid, signal.SIGTERM)
            dialogue_process.wait(timeout=5)
        except:
            try:
                dialogue_process.kill()
            except:
                pass

    if emotion_detection_running:
        try:
            stop_detection_service()
            emotion_detection_running = False

            try:
                script_dir = os.path.dirname(DIALOGUE_CONFIG['main_script_path'])
                emotion_files = [
                    os.path.join(script_dir, 'current_emotion.json'),
                    os.path.join(script_dir, 'current_emotion.txt')
                ]
                for emotion_file in emotion_files:
                    if os.path.exists(emotion_file):
                        os.remove(emotion_file)
                    else:
                        print(f"⚠ 情绪文件不存在: {emotion_file}")
            except Exception as e:
                print(f"⚠ 删除情绪文件失败: {str(e)}")
        except:
            pass

    if body_viewer_service_process and body_viewer_service_process.poll() is None:
        try:
            body_viewer_service_process.terminate()
            body_viewer_service_process.wait(timeout=3)
        except:
            try:
                body_viewer_service_process.kill()
            except:
                pass
        finally:
            body_viewer_service_process = None
            try:
                if os.path.exists(BODY_TRACKING_IMAGE_PATH):
                    os.remove(BODY_TRACKING_IMAGE_PATH)
            except:
                pass

    if tracking_process and tracking_process.poll() is None:
        try:
            pgid = os.getpgid(tracking_process.pid)
            os.killpg(pgid, signal.SIGKILL)
            tracking_process.wait(timeout=3)
        except:
            try:
                tracking_process.kill()
            except:
                pass
        finally:
            tracking_process = None

    session.clear()
    flash('已成功退出登录 / Successfully logged out', 'success')
    return redirect(url_for('login'))


if __name__ == '__main__':
    socketio.run(
        app,
        host=FLASK_CONFIG['HOST'],
        port=FLASK_CONFIG['PORT'],
        debug=FLASK_CONFIG['DEBUG'],
        allow_unsafe_werkzeug=True
    )
