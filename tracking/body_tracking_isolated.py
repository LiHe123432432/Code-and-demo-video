import subprocess
import signal
import sys
import os
import time
import threading

def main():
    if 'conda' in sys.executable or 'venv' in sys.executable:

    ros_distro = None
    for distro in ['humble', 'foxy', 'galactic', 'iron']:
        if os.path.exists(f'/opt/ros/{distro}'):
            ros_distro = distro
            break

    if not ros_distro:
        sys.exit(1)


    processes = []

    def cleanup_processes():
        for proc in processes:
            if proc and proc.poll() is None:
                try:
                    pgid = os.getpgid(proc.pid)
                    os.killpg(pgid, signal.SIGTERM)
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                        proc.wait(timeout=2)
                    except Exception:
                        proc.kill()
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    def signal_handler(sig, frame):
        cleanup_processes()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)


    log_dir = os.path.dirname(__file__)
    tracking_log = os.path.join(log_dir, 'tracking.log')

    clean_env = {}

    preserve_vars = [
        'PATH', 'HOME', 'USER', 'SHELL', 'TERM', 'LANG', 'LC_ALL',
        'LOGNAME', 'HOSTNAME', 'PWD', 'TMPDIR', 'XDG_RUNTIME_DIR',
        'DBUS_SESSION_BUS_ADDRESS', 'XDG_SESSION_TYPE'
    ]
    for key in preserve_vars:
        if key in os.environ:
            clean_env[key] = os.environ[key]

    if 'PATH' in clean_env:
        paths = clean_env['PATH'].split(':')
        filtered_paths = [p for p in paths
                         if 'conda' not in p.lower()
                         and 'anaconda' not in p.lower()
                         and '/envs/' not in p
                         and 'venv' not in p.lower()]
        clean_env['PATH'] = ':'.join(filtered_paths)

    clean_env['ROS_DOMAIN_ID'] = '0'
    clean_env['DISPLAY'] = os.environ.get('DISPLAY', ':0')
    clean_env['ROS_LOCALHOST_ONLY'] = '0'

    clean_env['PATH'] = '/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:' + clean_env.get('PATH', '')

    for key in list(clean_env.keys()):
        if key.startswith('PYTHON') or key == 'VIRTUAL_ENV' or key == 'CONDA_PREFIX':
            del clean_env[key]


    launch_cmd =
    with open(tracking_log, 'w') as log_file:
        log_file.write(f"=== 跟踪系统日志 - {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")

    tracking_log_file = open(tracking_log, 'a')
    tracking_process = subprocess.Popen(
        launch_cmd,
        shell=True,
        executable='/bin/bash',
        env=clean_env,
        stdout=tracking_log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True
    )
    processes.append(tracking_process)
    for i in range(20, 0, -1):
        if tracking_process.poll() is not None:
            try:
                with open(tracking_log, 'r') as f:
                    lines = f.readlines()
                    for line in lines[-20:]:
                        print(f"  {line.rstrip()}")
            except:
                pass
            tracking_log_file.close()
            cleanup_processes()
            sys.exit(1)
        time.sleep(1)

    if tracking_process.poll() is not None:
        tracking_log_file.close()
        cleanup_processes()
        sys.exit(1)


    try:
        last_check = time.time()
        start_time = time.time()
        while True:
            current_time = time.time()

            if tracking_process.poll() is not None:
                try:
                    with open(tracking_log, 'r') as f:
                        lines = f.readlines()
                        for line in lines[-20:]:
                            print(f"  {line.rstrip()}")
                except:
                    pass
                break

            if current_time - last_check > 30:
                runtime = int(current_time - start_time)
                last_check = current_time

            time.sleep(2.0)

    except KeyboardInterrupt:
        print("\n[退出] 用户中断")
    finally:
        try:
            tracking_log_file.close()
        except:
            pass
        cleanup_processes()


if __name__ == '__main__':
    main()
