"""Exercise generated batch scripts with controlled scheduler/model substitutes."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

COMMON = r'''
strip_inherited_slurm_env() { :; }
load_user_info() {
    CONTAINER_TYPE="$TEST_CONTAINER"
    ROOT_REMOTE="$TEST_ROOT/runs"
    CPUS_PER_TASK=4
    DATASET_SQUASH_MOUNTS=''
    USE_CUEQUIVARIANCE=''
    AF3_NEEDED=false
    WANDBKEY=''
}
find_repo_root() { echo "$TEST_ROOT"; }
print_cluster_config() { :; }
source_venv() { :; }
setup_pythonpath() { :; }
setup_env_vars() { :; }
resolve_hydra_config() { echo "RUN_NAME=probe OUT_DIR=$TEST_ROOT/output"; }
print_header() { :; }
write_env_file() { touch "$1"; }
emit_ulimit_block() { :; }
build_sbatch_header() { printf '#!/bin/bash\nset -e\n'; }
should_spawn_af2_daemons() { return 1; }
get_srun_cmd() { echo '--container-image=fake-image'; }
build_container_mounts_string() { echo '/fake'; }
build_container_env_cmds() { echo ':'; }
'''

WORKER = r'''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
args = dict(x.split('=', 1) for x in sys.argv[1:] if '=' in x)
record = dict(args=args, af3=os.getenv('AF3_DAEMON_RANK'),
              af2=os.getenv('AF2_DAEMON_RANK'),
              visible=os.getenv('CUDA_VISIBLE_DEVICES'),
              job=os.getenv('SLURM_JOB_ID'),
              step=os.getenv('SLURM_STEP_ID'),
              scheduler_mock=os.getenv('TEST_SRUN_RANK'))
Path(os.environ['TEST_RECORDS'], args['job_id']+'.json').write_text(json.dumps(record))
raise SystemExit(int(os.environ.get('TEST_WORKER_EXIT', '0')))
'''

SRUN = r'''#!/usr/bin/env python3
import os, subprocess, sys
from pathlib import Path
with Path(os.environ['TEST_SRUN_LOG']).open('a') as f:
    f.write(' '.join(sys.argv[1:])+'\n')
if os.environ.get('TEST_SRUN_FAIL') == '1':
    print('injected srun launch failure', file=sys.stderr)
    raise SystemExit(71)
args = sys.argv[1:]
while args and args[0].startswith('--'):
    args.pop(0)
env = dict(os.environ, TEST_SRUN_RANK=os.environ.get('AF3_DAEMON_RANK', '0'))
raise SystemExit(subprocess.call(args, env=env))
'''


def executable(path, content):
    path.write_text(content)
    path.chmod(0o755)


class LauncherCase:
    def __init__(self, root, source, container='none', gpus=1, njobs=1):
        self.root = root
        (root/'scripts').mkdir(parents=True)
        (root/'src/rfproteina').mkdir(parents=True)
        (root/'bin').mkdir()
        (root/'records').mkdir()
        (root/'.project-root').touch()
        shutil.copyfile(source, root/'scripts/launch_generate.sh')
        (root/'scripts/common.sh').write_text(COMMON)
        executable(root/'src/rfproteina/generate.py', WORKER)
        executable(root/'bin/sbatch', '#!/bin/bash\necho "Submitted batch job 12345"\n')
        executable(root/'bin/squeue', '#!/bin/bash\nexit 0\n')
        executable(root/'bin/scontrol', '#!/bin/bash\nif [[ "$2" == hostnames ]]; then echo mock-node; fi\n')
        executable(root/'bin/srun', SRUN)
        self.env = dict(os.environ, TEST_ROOT=str(root), TEST_CONTAINER=container,
                        TEST_RECORDS=str(root/'records'), TEST_SRUN_LOG=str(root/'srun.log'),
                        PATH=str(root/'bin')+os.pathsep+os.environ['PATH'],
                        SLURM_ARRAY_TASK_ID='0', SLURM_CPUS_ON_NODE='4',
                        SLURM_JOB_ID='12345', SLURM_STEP_ID='batch',
                        SLURM_JOB_NODELIST='mock-node', CUDA_VISIBLE_DEVICES='3')
        result = subprocess.run(['bash', str(root/'scripts/launch_generate.sh'),
                                 '--no-concatenate', '--gpus-per-job', str(gpus),
                                 '--njobs', str(njobs), 'seed=777'],
                                env=self.env, text=True, capture_output=True)
        if result.returncode:
            raise AssertionError(result.stdout+result.stderr)
        self.batch = root/'output/slurm_batch_script.sh'
        subprocess.run(['bash', '-n', str(self.batch)], check=True)

    def run(self, **settings):
        return subprocess.run(['bash', str(self.batch)], env=dict(self.env, **settings),
                              capture_output=True, text=True, timeout=15)

    def records(self):
        return [json.loads(p.read_text()) for p in sorted((self.root/'records').glob('*.json'))]

    def srun_calls(self):
        p = self.root/'srun.log'
        return p.read_text().splitlines() if p.exists() else []


class SingleGpuLaunch(unittest.TestCase):
    def case(self, **kwargs):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        return LauncherCase(Path(temporary.name), ROOT/'scripts/launch_generate.sh', **kwargs)

    def test_single_gpu_bypasses_srun_native_and_apptainer(self):
        for container in ('none', 'apptainer'):
            with self.subTest(container=container):
                case=self.case(container=container)
                result=case.run(TEST_SRUN_FAIL='1')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(case.srun_calls(), [])
                row,=case.records()
                self.assertEqual((row['af3'],row['af2']), ('0','0'))
                self.assertEqual(row['visible'], '3')
                self.assertEqual(row['step'], 'batch')
                self.assertEqual(row['args']['seed'], '777')

    def test_single_worker_failure_is_returned(self):
        case=self.case()
        self.assertEqual(case.run(TEST_WORKER_EXIT='23').returncode,23)

    def test_array_partitioning(self):
        case=self.case(njobs=3)
        for task in range(3):
            self.assertEqual(case.run(SLURM_ARRAY_TASK_ID=str(task)).returncode,0)
        self.assertEqual([r['args']['job_id'] for r in case.records()],['0','1','2'])
        self.assertTrue(all(r['args']['gen_njobs']=='3' for r in case.records()))

    def test_multiple_gpus_keep_srun_and_daemon_ranks(self):
        case=self.case(gpus=2,njobs=2)
        result=case.run();self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(len(case.srun_calls()),2)
        for row in case.records():
            self.assertEqual(row['af2'],row['args']['job_id'])
            self.assertEqual(row['af3'],row['args']['job_id'])
            self.assertEqual(row['scheduler_mock'],row['args']['job_id'])
        self.assertTrue(all('--gpus=1' in s and '--exclusive' in s for s in case.srun_calls()))

    def test_tail_array_skips_unneeded_slot(self):
        case=self.case(gpus=2,njobs=3)
        result=case.run(SLURM_ARRAY_TASK_ID='1')
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual([r['args']['job_id'] for r in case.records()],['2'])
        self.assertEqual(len(case.srun_calls()),1)

    def test_docker_still_uses_pyxis(self):
        for gpus in (1,2):
            with self.subTest(gpus=gpus):
                case=self.case(container='docker',gpus=gpus,njobs=gpus)
                # Do not execute containers: inspect the generated invocation.
                script=case.batch.read_text()
                self.assertIn('srun --exclusive --ntasks=1 --gpus=1',script)
                self.assertIn('--container-image=fake-image',script)
                self.assertNotIn('GEN_LAUNCH=()',script)

    def test_skipped_array_does_not_launch_worker(self):
        case=self.case(njobs=1)
        result=case.run(SLURM_ARRAY_TASK_ID='2')
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(case.records(),[])
        self.assertEqual(case.srun_calls(),[])


if __name__=='__main__':
    unittest.main(verbosity=2)
