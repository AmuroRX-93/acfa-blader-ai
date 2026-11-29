from pathlib import Path
import hashlib
import json
import shlex
import subprocess

work = Path(__file__).resolve().parent
root = work.parent
src_dir = work / 'source'
out_dir = work / 'bin'
out_dir.mkdir(parents=True, exist_ok=True)

commands = {
    Path(item['file']).name: item
    for item in json.loads((root / 'build/compile_commands.json').read_text())
}

base_archive = root / 'fixed60-render120-20261115/bin/objects.a'
orig_archive_in_relink = root / 'fps-unlock-20261026/bin/objects.a'
assert base_archive.exists(), f'Missing base archive: {base_archive}'

# Compile single self-contained player_blader_ai.cpp using exact sys_io.cpp toolchain flags.
item = commands['sys_io.cpp']
cmd = shlex.split(item['command'])
obj_ai = out_dir / 'player_blader_ai.cpp.obj'
cmd[cmd.index('-o') + 1] = str(obj_ai)
cmd[cmd.index('-c') + 1] = str(src_dir / 'player_blader_ai.cpp')
compile_log = out_dir / 'player_blader_ai.compile.log'
with compile_log.open('wb') as log:
    res = subprocess.run(cmd, cwd=item['directory'], stdout=log, stderr=subprocess.STDOUT)
if res.returncode != 0:
    raise RuntimeError('Compile failed:\n' + compile_log.read_text(errors='replace'))

# Link directly against UNMODIFIED fixed60-render120-20261115/bin/objects.a + player_blader_ai.cpp.obj + --wrap!
link = shlex.split((root / 'current-build-support/relink.sh').read_text().splitlines()[-1])
link[link.index(str(orig_archive_in_relink))] = str(base_archive)
exe_path = out_dir / 'acfa-player-ai.exe'
link[link.index('-o') + 1] = str(exe_path)

wraps = [
    '_ZN2rt4pads3getEiP13_XINPUT_STATE',
    '_ZN3ppu19hook_input_turn_setERNS_7ContextEPFvS1_E',
    '_ZN3ppu18hook_ac_turn_inputERNS_7ContextEPFvS1_E',
    '_ZN3ppu20hook_ac_turn_input_bERNS_7ContextEPFvS1_E',
    '_ZN3ppu19hook_ac_turn_updateERNS_7ContextEPFvS1_E',
    '_ZN3ppu16hook_look_updateERNS_7ContextEPFvS1_E',
    '_Z10f_00b14a10RN3ppu7ContextE',
    '_Z10f_008a96b0RN3ppu7ContextE',
    '_Z10f_00888fc8RN3ppu7ContextE',
    '_Z10f_0090c048RN3ppu7ContextE',
    '_Z10f_008ddf30RN3ppu7ContextE',
    '_Z10f_00893c50RN3ppu7ContextE',
    '_Z10f_007ec5c0RN3ppu7ContextE',
    '_Z10f_00eb8588RN3ppu7ContextE',
    '_Z10f_00eb9050RN3ppu7ContextE',
    '_Z10f_00eb8b58RN3ppu7ContextE',
    '_Z10f_00bb06d8RN3ppu7ContextE',
    '_Z10f_00eb8628RN3ppu7ContextE',
    '_Z10f_00bb0f18RN3ppu7ContextE',
    '_ZN3ppu16hook_fixed_frameERNS_7ContextEPFvS1_E',
    '_ZN2rt3gpu7display16wait_next_vblankEv',
    '_ZN2rt3gpu15present_textureEP24ID3D11ShaderResourceViewjj',
    '_ZN2rt3gpu8Recorder4DrawEjj',
    '_ZN2rt3gpu8Recorder11DrawIndexedEjji',
    '_ZN2rt3gpu8Recorder15UpdateConstantsEP12ID3D11BufferjPKvjj',
    '_ZN2rt3gpu8Recorder21ClearRenderTargetViewEP22ID3D11RenderTargetViewPKf',
    '_ZN2rt3gpu8Recorder21ClearDepthStencilViewEP22ID3D11DepthStencilViewjfh',
]
link.append(str(obj_ai))
link.append('-lws2_32')
for sym in wraps:
    link += ['-Xlinker', f'--wrap={sym}']

link_log = out_dir / 'link.log'
with link_log.open('wb') as log:
    res = subprocess.run(link, cwd=root / 'build', stdout=log, stderr=subprocess.STDOUT)
if res.returncode != 0:
    raise RuntimeError('Link failed:\n' + link_log.read_text(errors='replace'))

sha256 = hashlib.sha256(exe_path.read_bytes()).hexdigest()
report = {
    'exe': str(exe_path),
    'size_bytes': exe_path.stat().st_size,
    'sha256': sha256,
    'base_archive': str(base_archive),
    'objects_archive_modified': False,
    'wrapped_symbols': wraps,
    'toggle_controller': 'SELECT / BACK (XINPUT_GAMEPAD_BACK) in gameplay',
    'toggle_keyboard': 'F9',
    'control_layout': 'Auto-detected from live ACFA key assignment (Regular-A/B/Simple/Custom)',
}
(work / 'build-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
print(json.dumps(report, ensure_ascii=False, indent=2))
