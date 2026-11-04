"""Download exported 10f policies, their configuration and validation reports."""
import argparse
import getpass
import hashlib
import json
import sys
import time
from pathlib import Path

import paramiko


def download(sftp, remote, local, optional=False):
    try:
        info = sftp.stat(remote)
    except FileNotFoundError:
        if optional:
            return False
        raise
    local.parent.mkdir(parents=True, exist_ok=True)
    temporary = local.with_name(local.name+'.part')
    sftp.get(remote, str(temporary))
    if temporary.stat().st_size != info.st_size:
        raise RuntimeError('Incomplete download: '+remote)
    temporary.replace(local)
    return True


def sync_policy(sftp, root, destination, iteration, final=False):
    remote = root+'/validation' if final else root+'/validation/checkpoints/'+str(iteration)
    directory = destination/('iteration_'+str(iteration))
    report_path = remote+'/policy_{}.export.json'.format(iteration)
    with sftp.open(report_path) as stream:
        export = json.load(stream)
    checkpoint = export['checkpoint']
    files = {}
    for name in ('policy_{}.onnx'.format(iteration), 'policy_{}.pt'.format(iteration),
                 'policy_{}.export.json'.format(iteration), 'config.json'):
        download(sftp, remote+'/'+name, directory/name)
        files[name] = hashlib.sha256((directory/name).read_bytes()).hexdigest()
    download(sftp, checkpoint, directory/('checkpoint_{}.pt'.format(iteration)))
    download(sftp, checkpoint.rsplit('/', 1)[0]+'/configuration.json', directory/'configuration.json')
    for name in ('commands.json', 'stairs_probe.json', 'stairs.json', 'stairs_noise.json'):
        download(sftp, remote+'/'+name, directory/name, optional=True)
    metadata = {'server_root': root, 'iteration': iteration, 'checkpoint': checkpoint,
                'policy': str((directory/('policy_{}.onnx'.format(iteration))).resolve()),
                'downloaded_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'sha256': files}
    (directory/'download.json').write_text(json.dumps(metadata, indent=2)+'\n')
    (destination/'latest.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps({'downloaded_iteration': iteration, 'policy': metadata['policy']}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', required=True)
    parser.add_argument('--user', required=True)
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--password-stdin', action='store_true')
    args = parser.parse_args()
    password = sys.stdin.readline().rstrip('\r\n') if args.password_stdin else getpass.getpass()
    args.output.mkdir(parents=True, exist_ok=True)
    downloaded, last_progress, failures = set(), None, 0
    while True:
        client = paramiko.SSHClient()
        client.load_system_host_keys()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            client.connect(args.host, username=args.user, password=password, timeout=15)
            sftp = client.open_sftp()
            with sftp.open(args.root+'/job_status.json') as stream:
                status = json.load(stream)
            (args.output/'training_status.json').write_text(json.dumps(status, indent=2)+'\n')
            progress = (status['stage'], status.get('current_iteration', 0)//100)
            if progress != last_progress:
                print(json.dumps({'stage': status['stage'], 'iteration': status.get('current_iteration'),
                                  'quality': status.get('quality', {})}), flush=True)
                last_progress = progress
            iteration = status.get('quality', {}).get('checked_iteration', 0)
            if iteration and iteration not in downloaded and status.get('quality', {}).get('command_report'):
                sync_policy(sftp, args.root, args.output, iteration)
                downloaded.add(iteration)
            # The export report is written last, after ONNX/TorchScript consistency checks.
            if status['stage'] in ('validating', 'completed') and 5000 not in downloaded:
                sync_policy(sftp, args.root, args.output, 5000, final=True)
                downloaded.add(5000)
            if status['stage'] == 'completed':
                directory = args.output/'iteration_5000'
                for name in ('commands.json', 'stairs.json', 'stairs_noise.json'):
                    download(sftp, args.root+'/validation/'+name, directory/name)
                (directory/'training_status.json').write_text(json.dumps(status, indent=2)+'\n')
                print(json.dumps({'completed': True, 'passed_command_gate': status['passed_command_gate'],
                                  'passed_stair_gate': status['passed_stair_gate']}), flush=True)
                return
            if status['stage'] in ('failed', 'stopped_by_user'):
                raise RuntimeError('Server job ended: '+json.dumps(status))
            failures = 0
        except (OSError, EOFError, paramiko.SSHException) as error:
            failures += 1
            print(json.dumps({'sync_retry': failures, 'error': str(error)}), flush=True)
            if failures >= 10 or not args.watch:
                raise
        finally:
            client.close()
        if not args.watch:
            return
        time.sleep(30)


if __name__ == '__main__':
    main()
