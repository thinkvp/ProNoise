# ProNoise against ffmpeg's denoise filters on the synthetic clips (test\make_test_clip.ps1),
# scored against the clean clip. Run from Git Bash: bash test/ffmpeg_compare.sh
D=$(cd "$(dirname "$0")" && pwd); W=$D/work; X=$D/../plugin/build/pn_offline.exe
cd "$W" || exit 1
P(){ ffmpeg -hide_banner -nostats "$@" -i $W/clean.mkv -lavfi "[0]format=gbrp[a];[1]format=gbrp[b];[a][b]psnr=shortest=1;[0]format=gbrp[c];[1]format=gbrp[d];[c][d]ssim=shortest=1" -f null - 2>&1 | grep -o "average:[0-9.]*\|All:[0-9.]*" | tr '\n' ' '; }
F(){ t=$(date +%s%N); ffmpeg -v error -y -i $W/$1 -filter_complex "$2" -c:v ffv1 ff.mkv; e=$(( ($(date +%s%N)-t)/50000000 )); echo "$1 | $(P -i ff.mkv) | ${e} ms/frame | $2"; }
N(){ t=$(date +%s%N); $X $W/$1.bgra 1920 1080 pn.bgra -quiet -r 3 -luma 1.5 -chroma 2.25 -fine 0.3 -medium 0.25 -coarse 0.75 -temporal 0.1 -moving 3 -movingcap 2 $3 > pnlog.txt; e=$(grep "mean of" pnlog.txt | grep -o "total [0-9.]* ms"); echo "$1 | $(P -f rawvideo -pix_fmt bgra -s 1920x1080 -r 25 -i pn.bgra) | $e | ProNoise defaults $2"; }
for c in noisy_25.mkv cam_25.mp4; do echo "$c | $(P -i $W/$c) | input"; done
N noisy_25 "(all frames ready)" ""; N noisy_25 "(as Premiere plays)" "-device -half -history"
N cam_25 "(all frames ready)" ""; N cam_25 "(as Premiere plays)" "-device -half -history"
F noisy_25.mkv "format=gbrp,bm3d=sigma=500:block=8:bstep=4:group=16:range=9,format=bgr0"
F noisy_25.mkv "format=gbrp,dctdnoiz=sigma=12,format=bgr0"
F noisy_25.mkv "format=gbrp,fftdnoiz=sigma=60:prev=1:next=1,format=bgr0"
F noisy_25.mkv "format=gbrp,nlmeans=s=10:p=7:r=11,format=bgr0"
F cam_25.mp4 "format=gbrp,bm3d=sigma=250:block=8:bstep=4:group=16:range=9,format=bgr0"
F cam_25.mp4 "format=gbrp,dctdnoiz=sigma=14,format=bgr0"
F cam_25.mp4 "format=gbrp,fftdnoiz=sigma=40:prev=1:next=1,format=bgr0"
F cam_25.mp4 "format=gbrp,nlmeans=s=8:p=7:r=11,format=bgr0"
rm -f ff.mkv pn.bgra bt.mkv b_*.mkv; echo done
