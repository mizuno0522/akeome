# 7. add music and a small credit line to the silent video.
# usage: 7_music.py silent.mp4 music.mp3 "BGM:..." out.mp4 SECONDS
import sys,glob,subprocess,tempfile,os
from PIL import Image,ImageDraw,ImageFont,ImageFilter
v,m,text,out,T=sys.argv[1:5]+[float(sys.argv[5])]
f=sorted(glob.glob('/System/Library/Fonts/*W3.ttc'))[0];a=Image.new('RGBA',(1920,1080));ImageDraw.Draw(a).text((1868,1030),text,font=ImageFont.truetype(f,30),fill='white',anchor='rs')
s=Image.new('RGBA',a.size,(40,15,10,0));s.putalpha(a.getchannel('A').filter(ImageFilter.GaussianBlur(5)).point(lambda x:min(255,x*3)));png=os.path.join(tempfile.mkdtemp(),'c.png');Image.alpha_composite(s,a).save(png)
subprocess.run(['ffmpeg','-v','error','-y','-i',v,'-loop','1','-t',str(T),'-i',png,'-i',m,'-filter_complex',
 f'[1]fade=in:st={T-7}:d=1.2:alpha=1[c];[0][c]overlay=shortest=1,fade=in:st=0:d=1,fade=out:st={T-1.2}:d=1.2,format=yuv420p[v];[2]atrim=0:{T},afade=out:st={T-1.4}:d=1.4[a]',
 '-map','[v]','-map','[a]','-map_metadata','-1','-t',str(T),'-c:v','libx264','-preset','medium','-crf','19','-c:a','aac','-b:a','192k','-movflags','+faststart',out],check=True)
