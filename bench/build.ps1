param([string]$Repo,[string]$Destination)
$ErrorActionPreference='Stop'
if (Test-Path $Destination) { throw 'Choose a new empty location' }
$dest=(New-Item -Type Directory $Destination).FullName
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -property installationPath
& "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$rev='08c00f2becc85024ef5cb4d705e402bf9a65b0a0'
git -C $Repo archive --format=tar --output="$dest/src.tar" $rev
if ($LASTEXITCODE) { throw 'archive failed' }
foreach ($name in 'base','patched') {
 $src=(New-Item -Type Directory "$dest/$name").FullName
 tar -xf "$dest/src.tar" -C $src
 if ($LASTEXITCODE) {throw 'untar failed'}
 if ($name -eq 'patched') {
  git -C $src apply "$PSScriptRoot/research.patch"
  if ($LASTEXITCODE) {throw 'patch failed'}
 }
 $b="$src/b"
 cmake -S $src -B $b -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_C_FLAGS=-march=znver5 -DCMAKE_CXX_FLAGS=-march=znver5 -DGGML_NATIVE=OFF -DGGML_LLAMAFILE=ON -DGGML_OPENMP=ON -DGGML_CUDA=OFF -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF
 if ($LASTEXITCODE) {throw 'configure failed'}
 cmake --build $b --target llama -j 8
 if ($LASTEXITCODE) {throw 'build failed'}
 if ($name -eq 'base') {
  clang++ -std=c++17 -march=znver5 -O3 -DNDEBUG -I "$src/include" -I "$src/ggml/include" "$PSScriptRoot/warm.cpp" "$b/src/llama.lib" "$b/ggml/src/ggml-cpu.lib" "$b/ggml/src/ggml-base.lib" -o "$b/bin/warm.exe"
  if ($LASTEXITCODE) {throw 'worker failed'}
 } else {Copy-Item "$dest/base/b/bin/warm.exe" "$b/bin/"}
}
