@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo SprintVision HPC - Docker Compose launcher
echo ==========================================

docker info >nul 2>&1
if errorlevel 1 (
  echo Docker Desktop is not running or the Docker engine is unavailable.
  echo Start Docker Desktop, wait until it says Engine running, then try again.
  pause
  exit /b 1
)

docker compose version >nul 2>&1
if errorlevel 1 (
  echo Docker Compose v2 was not found. Update Docker Desktop and try again.
  pause
  exit /b 1
)

docker compose up -d --build
if errorlevel 1 (
  echo.
  echo Container startup failed. Showing recent build/container information:
  docker compose ps
  pause
  exit /b 1
)

echo.
echo SprintVision HPC should be available at:
echo http://localhost:8510
echo.
echo Logs:   docker compose logs -f sprintvision
echo Stop:   docker compose down
pause
