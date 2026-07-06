from gtts import gTTS
from pydub import AudioSegment
import librosa
import soundfile as sf
import os

# Step 1: Convert text to speech and save
text = "میں لاہور جا رہا ہوں۔"
tts = gTTS(text=text, lang='ur')
tts.save("original.mp3")

# Step 2: Convert MP3 to WAV (for librosa)
sound = AudioSegment.from_mp3("original.mp3")
sound.export("temp.wav", format="wav")

# Step 3: Load audio with librosa
y, sr = librosa.load("temp.wav", sr=None)

# Step 4: Apply pitch shift (lower = more male-like)
y_shifted = librosa.effects.pitch_shift(y=y, sr=sr, n_steps=-4)

# Step 5: Save output
sf.write("male_like_voice.wav", y_shifted, sr)

# Step 6: Play output (on Windows)
os.system("start male_like_voice.wav")
