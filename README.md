# facewatch

Linux (GNOME) дээр вэбкамераар царай таньж дэлгэцийг автоматаар түгжиж, тайлдаг жижиг хэрэгсэл.

OpenCV-ийн [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) загвар царай илрүүлж, [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) загвар хэн болохыг таньдаг. dlib болон compile хийх шаардлагагүй.

## Ажиллах журам

| Нөхцөл (дэлгэц нээлттэй) | Үйлдэл |
|---|---|
| Камерт өөр хүн ганцаараа | 3 секундэд түгжинэ |
| Камер таглагдсан (харанхуй, жигд зураг) | 3 секундэд түгжинэ |
| Хэн ч байхгүй | 10 секундэд түгжинэ |
| Эзэмшигч + өөр хүн | 60 секундийн дараа анхааруулга (түгжихгүй) |

| Нөхцөл (дэлгэц түгжээтэй) | Үйлдэл |
|---|---|
| Эзэмшигчийн царай | 1–2 секундэд тайлна (PAM) |
| Танихгүй / 2 хүн / таглагдсан | ердийн нууц үг |
| Компьютер асаад анх нэвтрэх | үргэлж нууц үг (keyring нээгдэнэ) |

Дэлгэц түгжээтэй үед түгжих service камерыг суллаж, тайлах модуль ашиглах боломжтой болгодог.

## Суулгах

```bash
git clone <this repo> ~/apps/facewatch
cd ~/apps/facewatch
./setup.sh                                     # venv, OpenCV, моделиуд, systemd unit
.venv/bin/python facewatch.py enroll           # царайгаа бүртгүүлэх (15 sample)
.venv/bin/python facewatch.py test             # таних оноог шалгах (Ctrl+C)
systemctl --user enable --now facewatch        # автоматаар түгжих
sudo ./install-unlock.sh                       # (заавал биш) царайгаар тайлах
```

`install-unlock.sh` скрипт `python3-opencv`-ийг apt-аар суулгаж, кодоо root эзэмшилтэй `/opt/facewatch` руу хуулна. Дараа нь self-test хийж, амжилттай болсон тохиолдолд л `/etc/pam.d/gdm-password` файлд `pam_exec` мөр нэмнэ. Анхны файлын нөөцийг `gdm-password.facewatch.bak` нэрээр үлдээнэ.

## Тохиргоо

`facewatch.service`-ийн `ExecStart` мөрөнд параметр нэмнэ:

```
--absent-seconds 10     хэн ч байхгүй үед түгжих хугацаа
--stranger-seconds 3    өөр хүн / таглагдсан үед түгжих хугацаа
--onlooker-seconds 60   хажууд өөр хүн байхад анхааруулах хугацаа
--threshold 0.40        эзэмшигч гэж үзэх оноо (cosine similarity)
--min-face-px 70        үүнээс жижиг (хол байгаа) царайг тооцохгүй
--debug                 алхам бүрийг log-д бичих (зөвхөн хөгжүүлэлтэд)
```

Дараа нь: `systemctl --user daemon-reload && systemctl --user restart facewatch`

## Log

```bash
journalctl --user -u facewatch -f -o cat      # түгжих (JSON)
sudo tail -f /var/log/facewatch-unlock.log    # тайлах (JSON)
```

## Устгах

```bash
sudo ./install-unlock.sh --remove
systemctl --user disable --now facewatch
rm ~/.config/systemd/user/facewatch.service
rm -r ~/.local/share/facewatch                 # бүртгэсэн царай
```

## Хязгаарлалт

- Энгийн RGB камер ашигладаг (IR биш) тул **зураг эсвэл видео үзүүлж тайлах боломжтой.** Нууц үгийг орлох хамгаалалт биш, тав тухыг нэмэх хэрэгсэл гэж үзээрэй.
- Зураг хадгалахгүй. Зөвхөн царайны 128 хэмжээст вектор `~/.local/share/facewatch/owner.npy`-д (0600 эрхтэй) хадгалагдана.
- Ubuntu 26.04, GNOME (Wayland, GDM) дээр туршсан.
