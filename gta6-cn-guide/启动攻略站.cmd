@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
where npm.cmd >nul 2>&1 || (echo 请先安装 Node.js 22.13 或更高版本。 & pause & exit /b 1)
if not exist node_modules\html2canvas\dist\html2canvas.min.js (
  call npm.cmd ci --no-audit --no-fund
  if errorlevel 1 (pause & exit /b 1)
)
call npm.cmd run build
if errorlevel 1 (pause & exit /b 1)
node start-local.mjs
if errorlevel 1 pause
