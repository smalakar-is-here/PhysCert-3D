sum5=hid@1.5*2048,vol@1.5*2048,geom@1.5*2048,lift@1.5*2048,geom+hid@1.5*2048
vl=TAG:0-3@1*1024
vl+geom=TAG:0-3+geom@1*2048
sum5+vl=hid@1.5*2048,vol@1.5*2048,geom@1.5*2048,lift@1.5*2048,geom+hid@1.5*2048,TAG:0-3@1*1024,TAG:0-3+geom@1*2048
sum5+vl2=hid@1.5*2048,vol@1.5*2048,geom@1.5*2048,lift@1.5*2048,geom+hid@1.5*2048,TAG:0-3@1*1024^3,TAG:0-3+geom@1*2048^3
allS+vl=hid@1.5*2048,vol@1.5*2048,geom@1.5*2048,lift@1.5*2048,geom+hid@1.5*2048,geom+d28@1*2048,hid+d28@1*2048,lift+d28@1*2048,TAG:0-3@1*1024^2,TAG:0-3+geom@1*2048^2,TAG:0-3+d28@1*2048^2
