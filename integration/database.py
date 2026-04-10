import json
import pymysql
from datetime import datetime
import hashlib
from config import MYSQL_CONFIG

class DatabaseManager:

    def __init__(self):
        self.config = MYSQL_CONFIG
        self.connection = None

    def connect(self):
        try:
            self.connection = pymysql.connect(
                host=self.config['host'],
                port=self.config['port'],
                user=self.config['user'],
                password=self.config['password'],
                database=self.config['database'],
                charset=self.config['charset'],
                cursorclass=pymysql.cursors.DictCursor
            )
            return True
        except pymysql.Error as e:
            print(f"数据库连接失败: {e}")
            return False

    def close(self):
        if self.connection:
            self.connection.close()

    def execute_query(self, query, params=None):
        try:
            with self.connection.cursor() as cursor:
                cursor.execute(query, params)
                return cursor.fetchall()
        except pymysql.Error as e:
            print(f"查询执行失败: {e}")
            return None

    def execute_update(self, query, params=None):
        try:
            with self.connection.cursor() as cursor:
                cursor.execute(query, params)
                self.connection.commit()
                return cursor.lastrowid if cursor.lastrowid else True
        except pymysql.Error as e:
            self.connection.rollback()
            print(f"更新执行失败: {e}")
            return None

    @staticmethod
    def hash_password(password):
        return hashlib.sha256(password.encode('utf-8')).hexdigest()


    def create_user(self, username, password):
        hashed_password = self.hash_password(password)
        query = """
            INSERT INTO users (username, password, created_at)
            VALUES (%s, %s, %s)
        """
        return self.execute_update(query, (username, hashed_password, datetime.now()))

    def get_user_by_username(self, username):
        query = "SELECT * FROM users WHERE username = %s"
        result = self.execute_query(query, (username,))
        return result[0] if result else None

    def verify_user(self, username, password):
        user = self.get_user_by_username(username)
        if user and user['password'] == self.hash_password(password):
            return user
        return None

    def update_last_login(self, user_id):
        query = "UPDATE users SET last_login = %s WHERE id = %s"
        self.execute_update(query, (datetime.now(), user_id))


    def save_chat_message(self, user_id, role, content, emotion=None, response_time=None):
        query = """
            INSERT INTO chat_history (user_id, role, content, emotion, timestamp, response_time)
            VALUES (%s, %s, %s, %s, %s, %s)
        """
        return self.execute_update(query, (user_id, role, content, emotion, datetime.now(), response_time))

    def get_user_chat_history(self, user_id, limit=50):
        query = """
            SELECT role, content, emotion, timestamp
            FROM chat_history
            WHERE user_id = %s
            ORDER BY id DESC
            LIMIT %s
        """
        result = self.execute_query(query, (user_id, limit))
        return list(reversed(result)) if result else []

    def get_chat_history_count(self, user_id):
        query = "SELECT COUNT(*) as count FROM chat_history WHERE user_id = %s"
        result = self.execute_query(query, (user_id,))
        return result[0]['count'] if result else 0

    def clear_user_chat_history(self, user_id):
        query = "DELETE FROM chat_history WHERE user_id = %s"
        self.execute_update(query, (user_id,))

    def format_history_for_llm(self, user_id, limit=20):
        history = self.get_user_chat_history(user_id, limit)
        if not history:
            return None

        formatted_text = "以下是你与该用户之前的聊天记录：\n\n"
        for record in history:
            role_name = "用户" if record['role'] == 'user' else "AI助手"
            time_str = record['timestamp'].strftime("%Y-%m-%d %H:%M:%S")
            emotion_info = f" [情绪: {record['emotion']}]" if record['emotion'] else ""
            formatted_text += f"[{time_str}] {role_name}{emotion_info}: {record['content']}\n"

        formatted_text += "\n请基于以上历史记录，继续与用户进行自然、连贯的对话。"
        return formatted_text


    def save_mmse_result(self, user_id, report):

        query = """
            INSERT INTO mmse_results (
                user_id, test_date, total_score, max_score,
                orientation_score, orientation_max,
                memory_score, memory_max,
                attention_score, attention_max,
                recall_score, recall_max,
                repetition_score, repetition_max,
                level, suggestion, answers_json
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """

        category_scores = report['category_scores']

        params = (
            user_id,
            datetime.now(),
            report['total_score'],
            report['max_score'],
            category_scores['定向力']['score'],
            category_scores['定向力']['max_score'],
            category_scores['记忆力']['score'],
            category_scores['记忆力']['max_score'],
            category_scores['注意力和计算力']['score'],
            category_scores['注意力和计算力']['max_score'],
            category_scores['回忆能力']['score'],
            category_scores['回忆能力']['max_score'],
            category_scores['复述能力']['score'],
            category_scores['复述能力']['max_score'],
            report['level'],
            report['suggestion'],
            json.dumps(report['answers'], ensure_ascii=False)
        )

        return self.execute_update(query, params)

    def get_user_mmse_results(self, user_id, limit=10):
        query = """
            SELECT * FROM mmse_results
            WHERE user_id = %s
            ORDER BY test_date DESC
            LIMIT %s
        """
        return self.execute_query(query, (user_id, limit))

    def get_latest_mmse_result(self, user_id):
        results = self.get_user_mmse_results(user_id, limit=1)
        return results[0] if results else None

    def get_mmse_result_by_id(self, result_id):
        query = """
            SELECT * FROM mmse_results
            WHERE id = %s
        """
        result = self.execute_query(query, (result_id,))
        return result[0] if result else None


def initialize_database():
    try:
        connection = pymysql.connect(
            host=MYSQL_CONFIG['host'],
            port=MYSQL_CONFIG['port'],
            user=MYSQL_CONFIG['user'],
            password=MYSQL_CONFIG['password'],
            charset=MYSQL_CONFIG['charset']
        )

        with connection.cursor() as cursor:
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS {MYSQL_CONFIG['database']} CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
            print(f"数据库 '{MYSQL_CONFIG['database']}' 创建成功或已存在")

            cursor.execute(f"USE {MYSQL_CONFIG['database']}")

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INT AUTO_INCREMENT PRIMARY KEY COMMENT '用户ID',
                    username VARCHAR(50) UNIQUE NOT NULL COMMENT '用户名',
                    password VARCHAR(64) NOT NULL COMMENT '密码（SHA256哈希）',
                    created_at DATETIME NOT NULL COMMENT '注册时间',
                    last_login DATETIME COMMENT '最后登录时间',
                    INDEX idx_username (username)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='用户表'
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chat_history (
                    id BIGINT AUTO_INCREMENT PRIMARY KEY COMMENT '记录ID',
                    user_id INT NOT NULL COMMENT '用户ID',
                    role ENUM('user', 'assistant') NOT NULL COMMENT '角色',
                    content TEXT NOT NULL COMMENT '消息内容',
                    emotion VARCHAR(20) COMMENT '用户情绪',
                    timestamp DATETIME NOT NULL COMMENT '时间戳',
                    response_time FLOAT DEFAULT NULL COMMENT '响应时间（秒）',
                    INDEX idx_user_id (user_id),
                    INDEX idx_timestamp (timestamp),
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='聊天记录表'
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS mmse_results (
                    id BIGINT AUTO_INCREMENT PRIMARY KEY COMMENT '记录ID',
                    user_id INT NOT NULL COMMENT '用户ID',
                    test_date DATETIME NOT NULL COMMENT '测试日期',
                    total_score INT NOT NULL COMMENT '总分',
                    max_score INT NOT NULL COMMENT '满分',
                    orientation_score INT NOT NULL COMMENT '定向力得分',
                    orientation_max INT NOT NULL COMMENT '定向力满分',
                    memory_score INT NOT NULL COMMENT '记忆力得分',
                    memory_max INT NOT NULL COMMENT '记忆力满分',
                    attention_score INT NOT NULL COMMENT '注意力和计算力得分',
                    attention_max INT NOT NULL COMMENT '注意力和计算力满分',
                    recall_score INT NOT NULL COMMENT '回忆能力得分',
                    recall_max INT NOT NULL COMMENT '回忆能力满分',
                    repetition_score INT NOT NULL COMMENT '复述能力得分',
                    repetition_max INT NOT NULL COMMENT '复述能力满分',
                    level VARCHAR(50) NOT NULL COMMENT '评估等级',
                    suggestion TEXT COMMENT '建议',
                    answers_json TEXT COMMENT '详细答案JSON',
                    INDEX idx_user_id (user_id),
                    INDEX idx_test_date (test_date),
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='MMSE测量结果表'
            """)

            connection.commit()

        connection.close()
        return True

    except pymysql.Error as e:
        print(f"数据库初始化失败: {e}")
        return False


if __name__ == '__main__':
    print("开始初始化数据库...")
    if initialize_database():
        print("\n数据库初始化成功！可以开始使用系统了。")
    else:
        print("\n数据库初始化失败，请检查配置和MySQL服务状态。")
