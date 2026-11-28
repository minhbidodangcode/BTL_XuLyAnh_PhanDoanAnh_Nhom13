@echo off
cd /d "%~dp0"
echo ========================================================
echo KHOI DONG IMAGE SEGMENTATION STUDIO
echo (K-means, Mean-shift, Watershed, SLIC Superpixels)
echo Thu muc: %CD%
echo ========================================================

REM Tu dong tao file credentials de bo qua buoc hoi Email
if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    (
        echo [general]
        echo email = ""
    ) > "%USERPROFILE%\.streamlit\credentials.toml"
)

echo Dang khoi dong may chu Streamlit...
echo Vui long cho trong giay lat...
echo.
streamlit run app.py
pause
