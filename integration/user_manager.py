from database import DatabaseManager
import sys


def list_users():
    db = DatabaseManager()
    if not db.connect():
        print("❌ 数据库连接失败！")
        return

    query = """
        SELECT
            u.id,
            u.username,
            u.created_at,
            u.last_login,
            COUNT(c.id) as chat_count
        FROM users u
        LEFT JOIN chat_history c ON u.id = c.user_id
        GROUP BY u.id
        ORDER BY u.id
    """

    users = db.execute_query(query)
    db.close()

    if not users:
        print("\n📭 当前没有注册用户")
        return

    print("\n" + "=" * 100)
    print("👥 用户列表")
    print("=" * 100)
    print(f"{'ID':<5} {'用户名':<20} {'注册时间':<20} {'最后登录':<20} {'聊天记录数':<10}")
    print("-" * 100)

    for user in users:
        user_id = user['id']
        username = user['username']
        created = user['created_at'].strftime('%Y-%m-%d %H:%M:%S')
        last_login = user['last_login'].strftime('%Y-%m-%d %H:%M:%S') if user['last_login'] else '从未登录'
        chat_count = user['chat_count']

        print(f"{user_id:<5} {username:<20} {created:<20} {last_login:<20} {chat_count:<10}")

    print("=" * 100)


def delete_user_by_id(user_id):
    db = DatabaseManager()
    if not db.connect():
        print("❌ 数据库连接失败！")
        return False

    user = db.execute_query("SELECT * FROM users WHERE id = %s", (user_id,))
    if not user:
        print(f"❌ 未找到ID为 {user_id} 的用户")
        db.close()
        return False

    username = user[0]['username']

    chat_count_result = db.execute_query(
        "SELECT COUNT(*) as count FROM chat_history WHERE user_id = %s",
        (user_id,)
    )
    chat_count = chat_count_result[0]['count'] if chat_count_result else 0

    print(f"\n⚠️  即将删除用户:")
    print(f"   ID: {user_id}")
    print(f"   用户名: {username}")
    print(f"   聊天记录数: {chat_count}")
    print(f"\n❗ 此操作将同时删除该用户的所有聊天记录，且无法恢复！")

    confirm = input("\n确认删除？输入 'YES' 继续: ")

    if confirm != 'YES':
        print("❌ 已取消删除操作")
        db.close()
        return False

    try:
        result = db.execute_update("DELETE FROM users WHERE id = %s", (user_id,))
        if result:
            print(f"\n✅ 成功删除用户 '{username}' (ID: {user_id})")
            print(f"✅ 同时删除了 {chat_count} 条聊天记录")
            db.close()
            return True
        else:
            print(f"❌ 删除失败")
            db.close()
            return False
    except Exception as e:
        print(f"❌ 删除时出错: {e}")
        db.close()
        return False


def delete_user_by_name(username):
    db = DatabaseManager()
    if not db.connect():
        print("❌ 数据库连接失败！")
        return False

    user = db.execute_query("SELECT * FROM users WHERE username = %s", (username,))
    if not user:
        print(f"❌ 未找到用户名为 '{username}' 的用户")
        db.close()
        return False

    user_id = user[0]['id']
    db.close()

    return delete_user_by_id(user_id)


def clear_user_chat_history(user_id):
    db = DatabaseManager()
    if not db.connect():
        print("❌ 数据库连接失败！")
        return False

    user = db.execute_query("SELECT * FROM users WHERE id = %s", (user_id,))
    if not user:
        print(f"❌ 未找到ID为 {user_id} 的用户")
        db.close()
        return False

    username = user[0]['username']

    chat_count_result = db.execute_query(
        "SELECT COUNT(*) as count FROM chat_history WHERE user_id = %s",
        (user_id,)
    )
    chat_count = chat_count_result[0]['count'] if chat_count_result else 0

    if chat_count == 0:
        print(f"ℹ️  用户 '{username}' 没有聊天记录")
        db.close()
        return True

    print(f"\n⚠️  即将清空用户的聊天记录:")
    print(f"   用户名: {username} (ID: {user_id})")
    print(f"   聊天记录数: {chat_count}")
    print(f"\n❗ 此操作将删除所有聊天记录，但保留用户账号！")

    confirm = input("\n确认清空？输入 'YES' 继续: ")

    if confirm != 'YES':
        print("❌ 已取消操作")
        db.close()
        return False

    try:
        db.clear_user_chat_history(user_id)
        print(f"\n✅ 成功清空用户 '{username}' 的 {chat_count} 条聊天记录")
        print(f"✅ 用户账号保留，下次登录将作为首次对话")
        db.close()
        return True
    except Exception as e:
        print(f"❌ 清空时出错: {e}")
        db.close()
        return False

def clear_user_mmse_records(user_id):
    db = DatabaseManager()
    if not db.connect():
        print("❌ 数据库连接失败！")
        return False

    user = db.execute_query("SELECT * FROM users WHERE id = %s", (user_id,))
    if not user:
        print(f"❌ 未找到ID为 {user_id} 的用户")
        db.close()
        return False

    username = user[0]['username']

    mmse_count_result = db.execute_query(
        "SELECT COUNT(*) as count FROM mmse_results WHERE user_id = %s",
        (user_id,)
    )
    mmse_count = mmse_count_result[0]['count'] if mmse_count_result else 0

    if mmse_count == 0:
        print(f"ℹ️  用户 '{username}' 没有认知评估记录")
        db.close()
        return True

    print(f"\n⚠️  即将清空用户的认知评估记录:")
    print(f"   用户名: {username} (ID: {user_id})")
    print(f"   认知评估记录数: {mmse_count}")
    print(f"\n❗ 此操作将删除所有MMSE测量记录，但保留用户账号！")

    confirm = input("\n确认清空？输入 'YES' 继续: ")

    if confirm != 'YES':
        print("❌ 已取消操作")
        db.close()
        return False

    try:
        result = db.execute_update("DELETE FROM mmse_results WHERE user_id = %s", (user_id,))
        if result is not None:
            print(f"\n✅ 成功清空用户 '{username}' 的 {mmse_count} 条认知评估记录")
            print(f"✅ 用户账号保留，可以重新进行认知评估")
            db.close()
            return True
        else:
            print(f"❌ 清空失败")
            db.close()
            return False
    except Exception as e:
        print(f"❌ 清空时出错: {e}")
        db.close()
        return False

def show_user_details(user_id):
    db = DatabaseManager()
    if not db.connect():
        print("❌ 数据库连接失败！")
        return

    user = db.execute_query("SELECT * FROM users WHERE id = %s", (user_id,))
    if not user:
        print(f"❌ 未找到ID为 {user_id} 的用户")
        db.close()
        return

    user = user[0]

    stats = db.execute_query("""
        SELECT
            COUNT(*) as total_messages,
            SUM(CASE WHEN role = 'user' THEN 1 ELSE 0 END) as user_messages,
            SUM(CASE WHEN role = 'assistant' THEN 1 ELSE 0 END) as ai_messages,
            MIN(timestamp) as first_chat,
            MAX(timestamp) as last_chat
        FROM chat_history
        WHERE user_id = %s
    """, (user_id,))

    stats = stats[0] if stats else None

    mmse_stats = db.execute_query("""
        SELECT
            COUNT(*) as total_tests,
            AVG(total_score) as avg_score,
            MAX(total_score) as max_score,
            MIN(total_score) as min_score,
            MIN(test_date) as first_test,
            MAX(test_date) as last_test
        FROM mmse_results
        WHERE user_id = %s
    """, (user_id,))

    mmse_stats = mmse_stats[0] if mmse_stats else None

    print("\n" + "=" * 60)
    print(f"👤 用户详情 - {user['username']}")
    print("=" * 60)
    print(f"用户ID:       {user['id']}")
    print(f"用户名:       {user['username']}")
    print(f"注册时间:     {user['created_at'].strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"最后登录:     {user['last_login'].strftime('%Y-%m-%d %H:%M:%S') if user['last_login'] else '从未登录'}")

    if stats and stats['total_messages'] > 0:
        print(f"\n💬 聊天统计:")
        print(f"总消息数:     {stats['total_messages']}")
        print(f"用户消息:     {stats['user_messages']}")
        print(f"AI回复:       {stats['ai_messages']}")
        print(f"首次对话:     {stats['first_chat'].strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"最后对话:     {stats['last_chat'].strftime('%Y-%m-%d %H:%M:%S')}")
    else:
        print(f"\n💬 聊天统计:    暂无对话记录")

    if mmse_stats and mmse_stats['total_tests'] > 0:
        print(f"\n🧠 认知评估统计:")
        print(f"测试次数:     {mmse_stats['total_tests']}")
        print(f"平均分数:     {mmse_stats['avg_score']:.1f}")
        print(f"最高分数:     {mmse_stats['max_score']}")
        print(f"最低分数:     {mmse_stats['min_score']}")
        print(f"首次测试:     {mmse_stats['first_test'].strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"最后测试:     {mmse_stats['last_test'].strftime('%Y-%m-%d %H:%M:%S')}")
    else:
        print(f"\n🧠 认知评估统计: 暂无测试记录")

    print("=" * 60)

    db.close()

def main_menu():
    while True:
        print("\n" + "=" * 60)
        print("🔧 用户管理工具")
        print("=" * 60)
        print("1. 查看所有用户")
        print("2. 查看用户详情")
        print("3. 删除用户（根据ID）")
        print("4. 删除用户（根据用户名）")
        print("5. 清空用户对话记录（保留账号）")
        print("6. 清空用户认知评估记录（保留账号）")
        print("0. 退出")
        print("=" * 60)

        choice = input("\n请选择操作 (0-6): ").strip()

        if choice == '1':
            list_users()

        elif choice == '2':
            try:
                user_id = int(input("\n请输入用户ID: ").strip())
                show_user_details(user_id)
            except ValueError:
                print("❌ 请输入有效的数字ID")

        elif choice == '3':
            try:
                user_id = int(input("\n请输入要删除的用户ID: ").strip())
                delete_user_by_id(user_id)
            except ValueError:
                print("❌ 请输入有效的数字ID")

        elif choice == '4':
            username = input("\n请输入要删除的用户名: ").strip()
            if username:
                delete_user_by_name(username)
            else:
                print("❌ 用户名不能为空")

        elif choice == '5':
            try:
                user_id = int(input("\n请输入用户ID: ").strip())
                clear_user_chat_history(user_id)
            except ValueError:
                print("❌ 请输入有效的数字ID")

        elif choice == '6':
            try:
                user_id = int(input("\n请输入用户ID: ").strip())
                clear_user_mmse_records(user_id)
            except ValueError:
                print("❌ 请输入有效的数字ID")

        elif choice == '0':
            print("\n👋 再见！")
            break

        else:
            print("❌ 无效选择，请重试")

if __name__ == '__main__':
    try:
        main_menu()
    except KeyboardInterrupt:
        print("\n\n👋 程序已退出")
        sys.exit(0)
