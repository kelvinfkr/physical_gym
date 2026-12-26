"""Dual heater scientific illustration. Run with Blender 3.3 LTS, CPU Cycles.
blender -b --factory-startup -P board.py -- board.png 2400 16
blender -b --factory-startup -P board.py -- board_60s.png 2400 16 60
Only the four component pad positions, header counts and pitch reflect the
layout extraction. Board corners, mounting, traces, ancillary parts, package
shapes and heights are illustrative. The traces are not an electrical netlist.
"""
import sys,math,bpy,os,json
from mathutils import Vector
from math import sin,cos,pi
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
out=args[0] if args else 'board.png'
w=int(args[1]) if len(args)>1 else 2400
n=int(args[2]) if len(args)>2 else 16
time=int(args[3]) if len(args)>3 else None
# Only these four lumped temperatures are available. No spatial interpolation.
# The linear case is simulated with 5% Q1, Q2 at 80% for 20 s, then 100%.
temps={20:[40.576391319546,37.301323035832,42.069484021568,36.321819410351],
       60:[37.483379351612,41.189006204895,38.582643281891,39.861953983513]}
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene
s.render.engine='CYCLES'
s.cycles.device='CPU'
s.cycles.samples=n
s.cycles.max_bounces=5
s.cycles.use_denoising=True
s.cycles.seed=521
s.render.resolution_percentage=100
s.render.resolution_x=w
s.render.resolution_y=round(w*.768)
s.render.image_settings.color_mode='RGBA'
s.render.image_settings.file_format='PNG'
s.render.film_transparent=True
s.render.filepath=os.path.abspath(out)
s.view_settings.view_transform='Standard'
s.world=bpy.data.worlds.new('Softbox')
s.world.color=(.32,.37,.5)
def mat(name,rgb,metal=0,rough=.34,emit=0):
 m=bpy.data.materials.new(name)
 m.use_nodes=True
 p=m.node_tree.nodes.get('Principled BSDF')
 p.inputs['Base Color'].default_value=(*rgb,1)
 p.inputs['Metallic'].default_value=metal
 p.inputs['Roughness'].default_value=rough
 if emit:
  p.inputs['Emission'].default_value=(*rgb,1)
  p.inputs['Emission Strength'].default_value=emit
 return m
green=mat('Midnight solder mask',(.006,.066,.089),.26,.39)
trace=mat('Copper under mask',(.009,.128,.15),.42,.27)
edge=mat('Fiberglass',(.21,.22,.112),.21,.48)
ink=mat('Silk',(.78,.85,.84),.07,.48)
gold=mat('Gold',(.93,.506,.109),.88,.235)
copper=mat('Brass',(.71,.275,.051),.91,.26)
silver=mat('Nickel',(.59,.67,.75),.92,.23)
black=mat('Epoxy',(.018,.023,.032),.14,.33)
grey=mat('Dark grey',(.055,.062,.078),.16,.41)
cer=mat('Ceramic',(.354,.18,.054),.1,.44)
dark=mat('Recess',(.003,.006,.009),0,.48)
led=mat('Active LED',(.99,.185,.015),.1,.18,.45)
blue=mat('Connector',(.016,.154,.37),.21,.32)
def obj(n,data,pos,m):
 a=bpy.data.objects.new(n,data)
 s.collection.objects.link(a)
 a.location=pos
 if m:data.materials.append(m)
 return a
def mesh(n,v,f,pos,m,b=0):
 h=bpy.data.meshes.new(n)
 h.from_pydata(v,[],f)
 h.update()
 o=obj(n,h,pos,m)
 if b:
  j=o.modifiers.new('Fillet','BEVEL');j.width=b;j.segments=3;j.harden_normals=True
  j=o.modifiers.new('Normals','WEIGHTED_NORMAL')
 return o
def slab(n,x,y,z,pts,d,m,b=0):
 k=len(pts)
 v=[(a,c,Z) for Z in (-d/2,d/2) for a,c in pts]
 fs=[tuple(reversed(range(k))),tuple(range(k,2*k))]+[(i,(i+1)%k,(i+1)%k+k,i+k) for i in range(k)]
 return mesh(n,v,fs,(x,y,z),m,b)
def box(x,y,z,a,b,d,m,r=.02,n='Part'):
 return slab(n,x,y,z,[(-a/2,-b/2),(a/2,-b/2),(a/2,b/2),(-a/2,b/2)],d,m,r)
def cyl(x,y,z,r,d,m,b=0,k=36):
 return slab('Post',x,y,z,[(r*cos(i*2*pi/k),r*sin(i*2*pi/k))for i in range(k)],d,m,b)
def txt(t,x,y,z,h,m=ink,face=False):
 c=bpy.data.curves.new('Mark','FONT');c.body=t;c.align_x='CENTER';c.align_y='CENTER';c.size=h;c.extrude=.007;c.bevel_depth=.003;c.bevel_resolution=1
 a=obj(t,c,(x,y,z),m)
 if face:a.rotation_euler.x=pi/2
 return a
def line(pts,m=trace,d=.26,z=.014):
 for (x,y),(X,Y) in zip(pts,pts[1:]):
  a=box((x+X)/2,(y+Y)/2,z,math.hypot(Y-y,X-x)+d*.42,d,.02,m,0)
  a.rotation_euler.z=math.atan2(Y-y,X-x)
def frame(x,y,a,b):
 q=[(x+a*i/2,y+b*j/2) for i,j in [(-1,-1),(1,-1),(1,1),(-1,1),(-1,-1)]]
 line(q,ink,.14,.046)
def tab(x,y):
 # Extrude the exact circular through-hole as a quad ring, with the exterior
 # edge following a square path. Its lower 2 mm are inside the package.
 v=[];f=[];k=64
 for Y in (-.6,.6):
  for r in (0,1):
   for i in range(k):
    a=i*2*pi/k
    L=5.04/max(abs(cos(a)),abs(sin(a))) if r else 1.77
    v.append((L*cos(a),Y,L*sin(a)))
 for i in range(k):
  j=(i+1)%k
  f.extend([(i,i+k,j+k,j),(j+2*k,j+3*k,i+3*k,i+2*k),(j+k,i+k,i+3*k,j+3*k),(i,j,j+2*k,i+2*k)])
 mesh('TO-220 exposed tab',v,f,(x,y+1.5,17.6),silver,.11)
def therm(label,base):
 if time is None:return base
 i=['Q1','Q2','T1','T2'].index(label)
 t=temps[time][i]
 a=max(0,min((t-36)/7,1))
 return mat(label+' %.5f C'%t,(.022+.925*a**1.25,.112+.29*(1-a),.42*(1-a)**2+.01),.15,.31,.12)
# Millimetres, centred on the board. Y increases away from the viewer.
pts=[(-33,-26.65),(32.5,-26.65),(34.3,-24.85),(34.3,24.85),(32.5,26.65),(-33,26.65),(-34.3,25.35),(-34.3,-25.35)]
slab('Fiberglass',0,0,-.84,pts,1.44,edge,.105)
slab('Solder mask',0,0,-.085,pts,.17,green,.06)
slab('Bottom mask',0,0,-1.54,pts,.19,green,.04)
for side in [-1,1]:
 for i in range(7):
  x=side*(4+2.45*i)
  line([(x,-22),(x,-19.6+.61*i),(x-side*4,-15.6+.61*i),(x-side*4,-8.6),(side*(7.64+(i%3-1)*1.27),-4)],trace,.22)
 for i in range(6):
  x=side*(7.64+(i%3-1)*2.54);j=6.5+(i%3)*1.1
  line([(x,2.65),(x,j),(x+side*5,j+5),(x+side*5,16),(side*(17+i*1.25),21.8)],trace,.48 if i%2 else .24)
 for i in range(5):
  x=side*(19.25+i*1.24)
  line([(x,-19),(x,-9+i*.6),(x+3*side,-6+i*.6),(x+3*side,7-i*.75),(x,10-i*.75),(x,16.4)],trace,.24)
 for i in range(3):
  line([(side*2.5,2+2*i),(side*2.5,10+i*.8),(side*(9-i),16.5),(side*(9-i),22)],trace,.23)
 for sy in [-1,1]:
  x=side*30.1;y=sy*21.8
  cyl(x,y,.05,2.47,.1,gold,.035);cyl(x,y,.113,1.53,.05,dark)
  for i in range(10):
   a=i*pi/5
   cyl(x+2*cos(a),y+2*sin(a),.11,.157,.03,green)
 for j in range(9):
  x=side*30;y=-12+j*3.2
  cyl(x,y,.04,.47,.065,gold);cyl(x,y,.09,.21,.04,dark)
# Header pin groups
for y,c in ((22.8,18),(-22.8,14)):
 for i in range(c):
  x=(i-(c-1)/2)*2.54+(-1.27 if i<c//2 else 1.27)
  box(x,y,1.25,2.52,2.5,2.44,black,.24)
  box(x,y,2.52,.63,.63,9.1,gold,.095)
  box(x,y,-2.75,.62,.62,2.7,gold,.09)
  txt(str(i+1),x,y+(-2.38 if y>0 else 2.38),.045,.94)
def smd(x,y,material):
 box(x,y,.48,3.06,1.52,.8,material,.16)
 for dx in [-1.36,1.36]:
  box(x+dx,y,.48,.54,1.58,.87,silver,.074)
  box(x+dx,y,.1,1.05,1.91,.15,gold,.05)
for side in (-1,1):
 for j in range(4):
  smd(side*18,-4.1+2.6*j,cer if j%2 else black)
  txt('R'+str(j+1),side*21,-4.1+2.6*j,.07,.87)
 for j in range(4):smd((4.75+j*4.25)*side,14.4,cer if j==1 else black)
 for j in range(5):
  cyl(side*(14+j*1.07),9,.04,.39,.072,gold);cyl(side*(14+j*1.07),9,.09,.2,.03,dark)
 for j in range(3):
  smd((2.35+j*4.4)*side,-13.45,cer if j!=1 else black)
 for j in range(4):
  cyl(side*(2.35+j*1.6),-17.26,.08,.51,.1,gold,.01)
# Power terminal
for idx in range(2):
 x=-25.7;y=-3.3+idx*5.5
 box(x,y,4.91,7.6,5.42,9.62,blue,.38)
 box(x-3.82,y,4.13,.14,3.35,4.82,dark,.065)
 cyl(x,y,9.73,1.93,.12,dark)
 cyl(x,y,9.88,1.58,.21,silver,.092)
 box(x,y,10.001,2.81,.27,.04,dark,.01).rotation_euler.z=.65*idx+.14
for x,y in [(25,9.2),(-24,9.7)]:
 cyl(x,y,3.91,3.04,7.74,black,.19)
 cyl(x,y,7.8,2.81,.23,silver,.1)
 cyl(x,y,7.92,2.22,.07,grey,.01)
 for i in range(3):box(x,y,7.975,4.12,.064,.045,black,0).rotation_euler.z=i*pi/3
for i in range(2):
 x=24.8;y=-2.54+i*3.72
 box(x,y,.97,3.38,2.42,1.82,grey,.21)
 box(x,y,2,2.35,1.58,.53,led if i else ink,.21)
for idx in range(2):
 x=[-1,1][idx]*15.277691673536685/2
 y=3.4
 q='Q'+str(2-idx);t='T'+str(2-idx)
 for a in [-2.54,0,2.54]:
  cyl(x+a,y,.089,.98,.15,gold,.05)
  cyl(x+a,y,.24,.81,.27,silver,.09)
  box(x+a,y,2.9,.77,.53,5.82,silver,.075)
  box(x+a,y,4.65,1.52,.56,1.7,silver,.11)
 tab(x,y)
 box(x,y,10.4,10.16,4.4,10.58,therm(q,black),.29,'TO-220')
 box(x,y,15.36,9.83,4.57,.34,grey,.085)
 txt(q,x,y-2.215,11.74,3.04,ink,True)
 txt('TIP31C',x,y-2.22,9.44,1.28,ink,True)
 txt('HEATER',x,y-2.22,8.22,.83,ink,True)
 yy=y-5.126067600989282
 for a in [-1.27,0,1.27]:
  cyl(x+a,yy,.09,.54,.155,gold,.045)
  box(x+a,yy,1.61,.41,.38,3.31,silver,.045)
 # D-shaped sensor
 poly=[(-2.45,-.93),(2.45,-.93)]+[(2.45*cos(i*pi/24),1.95*sin(i*pi/24))for i in range(25)]
 slab('TMP36 sensor',x,yy,4.93,poly,4.54,therm(t,grey),.17)
 txt(t,x,yy-.956,5.15,1.74,ink,True)
 txt('TMP36',x,yy-.956,3.83,.72,ink,True)
 frame(x,yy,5.84,3.82)
 frame(x,y,9.81,3.44)
 txt(t,x,yy-4.55,.058,2.42)
 txt(q,x+[-1,1][idx]*5.96,y-.32,.058,1.52)
txt('PHYSICAL   GYM',0,-9.68,.063,2.32)
for x in (24.5,-24.5):
 frame(x,-12.5,5.38,7.23)
 box(x,-12.5,1.11,4.2,5.58,1.91,black,.26)
 for a in (-1,1):
  for i in range(4):
   box(x+2.46*a,-14.38+1.26*i,.41,1.33,.55,.64,silver,.1)
 cyl(x-1.38,-14.36,2.081,.34,.03,grey)
def point(o,p):
 o.rotation_euler=(Vector(p)-o.location).to_track_quat('-Z','Y').to_euler()
def area(loc,size,energy,color):
 a=bpy.data.lights.new('Softbox','AREA');a.energy=energy;a.color=color;a.shape='DISK';a.size=size
 o=obj('Light',a,loc,None);point(o,(0,0,2))
area((-42,-22,82),57,78000,(.86,.92,1))
area((55,-35,38),38,48500,(1,.84,.66))
area((-53,53,36),34,32500,(.69,.86,1))
area((12,-45,8),47,14500,(.74,.8,1))
cam=bpy.data.cameras.new('Board overview')
s.camera=obj('Board camera',cam,(29,-105,96),None)
point(s.camera,(0,0,0.5))
cam.type='ORTHO';cam.ortho_scale=85.3
bpy.context.view_layer.update()
from bpy_extras.object_utils import world_to_camera_view
for name,x,y,z in [('Q1',7.639,1.2,11.74),('Q2',-7.639,1.2,11.74),('T1',7.639,-2.68,5.15),('T2',-7.639,-2.68,5.15)]:
 u,v,_=world_to_camera_view(s,s.camera,Vector((x,y,z)))
 print('Label',name,round(u,5),round(1-v,5))
bpy.ops.render.render(write_still=True)
