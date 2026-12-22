# PPO models vs the final MCTS (+ dqn_fo + random), both boards, 50 games each.
# Edit the SETTINGS block, then run this file from anywhere:
#     powershell -ExecutionPolicy Bypass -File .\run_ppo_vs_mcts.ps1
# (your .venv must be active in the terminal)

# ------------------------------ SETTINGS ------------------------------
# Folder that CONTAINS the final_project folder:
$ProjectRoot = "C:\Users\anhal\Documents\School\Game AI in Practice\BattleSnake\battlesnake-ppo-main\battlesnake-ppo-main"

# The final MCTS file (full path):
$MctsFile = "C:\Users\anhal\Documents\School\Game AI in Practice\BattleSnake\battlesnake-ppo-main\battlesnake-ppo-main\final_project\snake-mcts-main\snake-mcts-main\blackout\snake_blackout_combined.py"

# Models to test (names of folders in final_project\runs_ppo):
$ModelNames = @("ppoA_ft_s0", "ppoA_ft_s1", "ppoA_ft_s2")
# To add the fine-tuned models too, use instead:
# $ModelNames = @("ppo2_fo_s0","ppo2_fo_s1","ppo2_fo_s2","ppoA_ft_s0","ppoA_ft_s1","ppoA_ft_s2")

$Games = 50
# -----------------------------------------------------------------------

Set-Location $ProjectRoot
$Csv = "final_project\results\ppo_vs_final_mcts.csv"
$Log = "final_project\results\ppo_vs_final_mcts_log.txt"
New-Item -ItemType Directory -Force -Path "final_project\results" | Out-Null

# 1. Make sure no MCTS setting has been changed by environment variables.
$changed = Get-ChildItem Env: | Where-Object { $_.Name -match "ISMCTS|EXPLORATION|FOOD_DECAY|ENEMY_TAIL|UNCERTAINTY|TIME_BUDGET|ROLLOUT|MAX_COMBINED" }
if ($changed) {
    Write-Host "WARNING: these environment variables change the MCTS settings:" -ForegroundColor Yellow
    $changed | Format-Table Name, Value
    Write-Host "Remove them (Remove-Item Env:NAME) unless that is what you want." -ForegroundColor Yellow
}

# 2. Check that the files exist.
if (-not (Test-Path $MctsFile)) { Write-Host "MCTS file not found: $MctsFile" -ForegroundColor Red; exit 1 }
$ModelPaths = @()
foreach ($m in $ModelNames) {
    $p = "final_project/runs_ppo/$m/best.zip"
    if (-not (Test-Path $p)) { Write-Host "Model not found: $p" -ForegroundColor Red; exit 1 }
    $ModelPaths += $p
}

# 3. Check that our MCTS works inside the simulator (stops here if it does not).
Write-Host "Checking the MCTS..." -ForegroundColor Cyan
python -m final_project.blackout.eval_heldout --check --mcts-file $MctsFile
if ($LASTEXITCODE -ne 0) {
    Write-Host "The MCTS check failed. Copy the error above and send it for help." -ForegroundColor Red
    exit 1
}

# 4. Play the games: every model on the full board and on blackout.
#    Each finished model/board prints one line and is appended to the CSV.
Write-Host "Playing $Games games per model and board..." -ForegroundColor Cyan
python -m final_project.blackout.eval_heldout @ModelPaths --mcts-file $MctsFile --games $Games --opponents my_mcts dqn_fo random --out $Csv

# 5. Show the saved results.
Write-Host "`nSaved to $Csv" -ForegroundColor Green
Import-Csv $Csv | Format-Table model, board, points, ci95, win_rate, mean_place, places, timeouts, opp_errors, seconds -AutoSize
Write-Host "Reminder: opp_errors must be 0. Random play scores about 0.75 points, 25% wins, 2.5 mean place."