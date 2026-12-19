"""Kirim hanya kalimat panduan ke gTTS dan kembalikan MP3 tanpa berkas sementara."""
from io import BytesIO
import sys

import requests
from gtts import gTTS


class VerifiedSession(requests.Session):
    def send(self, request, **kwargs):
        kwargs.update(verify=True, timeout=5)
        return super().send(request, **kwargs)


if __name__ == "__main__":
    # gTTS 2.2.4 menonaktifkan verifikasi TLS. Batasi perubahan ke proses suara ini.
    requests.Session = VerifiedSession
    buffer = BytesIO()
    gTTS(text=sys.argv[1], lang="id").write_to_fp(buffer)
    sys.stdout.buffer.write(buffer.getvalue())
