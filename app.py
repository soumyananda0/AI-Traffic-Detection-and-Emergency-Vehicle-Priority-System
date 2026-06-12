
import os, math, tempfile, requests
import torch
import ultralytics.nn.tasks
from ultralytics import YOLO
import numpy as np
from PIL import Image, ImageDraw
import folium
import gradio as gr

torch.serialization.add_safe_globals([
    ultralytics.nn.tasks.DetectionModel
])

model_coco = YOLO("yolov8n.pt")
model_v2   = YOLO("v2_best.pt")
print("Models loaded")

CLASSES  = ["emergency_vehicle","bicycle","bus","car","motorbike","person"]
COCO_MAP = {1:"bicycle",2:"car",3:"motorbike",5:"bus",0:"person"}
VEHICLE_WEIGHTS = {
    "emergency_vehicle":0,"bicycle":0.5,
    "bus":3.0,"car":1.0,"motorbike":0.5,"person":0.3
}
MAX_WEIGHTED = 30

INTERSECTIONS = [
    {"name":"Patna Womens College Crossing","coords":(25.6173,85.1142)},
    {"name":"Boring Road Square",           "coords":(25.6165,85.1135)},
    {"name":"SK Puri Crossing",             "coords":(25.6155,85.1128)},
    {"name":"Nageshwar Colony Crossing",    "coords":(25.6145,85.1120)},
    {"name":"Rajendra Nagar Crossing",      "coords":(25.6135,85.1112)},
    {"name":"AN College Pani Tanki",        "coords":(25.6125,85.1105)},
]
HOSPITALS = [
    {"name":"Jyoti Punj Hospital",         "coords":(25.6118,85.1098)},
    {"name":"Paras HMRI Hospital",         "coords":(25.6201,85.1044)},
    {"name":"Ruban Memorial Hospital",     "coords":(25.6089,85.1176)},
    {"name":"Patna Medical College",       "coords":(25.6237,85.1338)},
    {"name":"Medanta Hospital Patna",      "coords":(25.5941,85.0833)},
    {"name":"Big Apollo Spectra Hospital", "coords":(25.6174,85.1398)},
]

def haversine(c1, c2):
    R = 6371
    la1,lo1 = math.radians(c1[0]),math.radians(c1[1])
    la2,lo2 = math.radians(c2[0]),math.radians(c2[1])
    a = (math.sin((la2-la1)/2)**2 +
         math.cos(la1)*math.cos(la2)*math.sin((lo2-lo1)/2)**2)
    return R*2*math.asin(math.sqrt(a))

def find_nearest_hospital(origin):
    ranked = sorted(HOSPITALS, key=lambda h: haversine(origin,h["coords"]))
    best, best_dist = None, float("inf")
    for h in ranked[:3]:
        try:
            wp  = str(origin[1])+","+str(origin[0])+";"+str(h["coords"][1])+","+str(h["coords"][0])
            url = "http://router.project-osrm.org/route/v1/driving/"+wp+"?overview=false"
            r   = requests.get(url, timeout=8)
            if r.status_code == 200:
                d = r.json()["routes"][0]["legs"][0]["distance"]
                if d < best_dist:
                    best_dist = d
                    best = dict(h)
                    best["road_distance_m"] = d
                    best["distance_km"] = round(d/1000,2)
        except Exception:
            pass
    if best is None:
        best = dict(ranked[0])
        best["distance_km"] = round(haversine(origin,ranked[0]["coords"]),2)
        best["road_distance_m"] = None
    return best

def get_osrm_route(coords_latlon):
    try:
        wp  = ";".join([str(lng)+","+str(lat) for lat,lng in coords_latlon])
        url = "http://router.project-osrm.org/route/v1/driving/"+wp+"?overview=full&geometries=geojson"
        r   = requests.get(url, timeout=10)
        if r.status_code == 200:
            data  = r.json()
            route = data["routes"][0]
            return route["geometry"], route["legs"][0]["duration"], route["legs"][0]["distance"]
    except Exception as e:
        print("OSRM error: "+str(e))
    return None, None, None

def analyze_image(img_array, conf):
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        Image.fromarray(img_array).save(tmp.name)
        path = tmp.name
    counts    = {c:0 for c in CLASSES}
    all_boxes = []
    emergency = False
    for box in model_coco.predict(path,imgsz=640,conf=conf,verbose=False,classes=list(COCO_MAP.keys()))[0].boxes:
        cid = int(box.cls)
        if cid not in COCO_MAP:
            continue
        name = COCO_MAP[cid]
        counts[name] += 1
        all_boxes.append((name, float(box.conf), box.xyxy[0].tolist()))
    for box in model_v2.predict(path,imgsz=640,conf=0.55,verbose=False,classes=[0])[0].boxes:
        counts["emergency_vehicle"] += 1
        emergency = True
        all_boxes.append(("emergency_vehicle", float(box.conf), box.xyxy[0].tolist()))
    os.unlink(path)
    weighted = sum(VEHICLE_WEIGHTS[c]*n for c,n in counts.items())
    score    = min(weighted/MAX_WEIGHTED,1.0)
    level    = "low" if score<0.25 else "medium" if score<0.50 else "high" if score<0.75 else "critical"
    return counts, score, level, emergency, all_boxes

def draw_boxes(img_array, all_boxes):
    COLORS = {
        "emergency_vehicle":(255,0,0),"bicycle":(0,255,0),
        "bus":(30,144,255),"car":(255,165,0),
        "motorbike":(148,0,211),"person":(0,188,212),
    }
    img  = Image.fromarray(img_array).convert("RGB")
    draw = ImageDraw.Draw(img)
    for name,conf,xyxy in all_boxes:
        color        = COLORS.get(name,(255,255,255))
        x1,y1,x2,y2 = [int(v) for v in xyxy]
        lw = 4 if name=="emergency_vehicle" else 2
        for i in range(lw):
            draw.rectangle([x1-i,y1-i,x2+i,y2+i],outline=color)
        label = name+" "+str(round(conf,2))
        draw.rectangle([x1,y1-18,x1+len(label)*7,y1],fill=color)
        draw.text((x1+2,y1-16),label,fill="white")
    return np.array(img)

def congestion_color(level):
    return {"low":"green","medium":"orange","high":"red","critical":"darkred"}.get(level,"gray")

def make_grid(imgs):
    size    = (320,240)
    resized = [np.array(Image.fromarray(img).resize(size)) for img in imgs]
    return np.vstack([np.hstack(resized[:3]), np.hstack(resized[3:6])])

def build_map(inter_data, emergency_idx, route_geometry, nearest_hospital, duration_s, distance_m):
    m = folium.Map(location=[25.6150,85.1125], zoom_start=14, tiles="OpenStreetMap")

    for h in HOSPITALS:
        is_nearest = (nearest_hospital is not None and h["name"]==nearest_hospital["name"])
        popup_text = "<b>Hospital: "+h["name"]+"</b>"
        if is_nearest:
            popup_text += "<br><b style='color:red'>NEAREST HOSPITAL</b>"
            popup_text += "<br>"+str(nearest_hospital.get("distance_km","?"))+" km"
        folium.Marker(
            location=h["coords"],
            icon=folium.Icon(color="red" if is_nearest else "lightgray", icon="plus", prefix="fa"),
            popup=folium.Popup(popup_text, max_width=200),
            tooltip="Hospital: "+h["name"]+(" NEAREST" if is_nearest else "")
        ).add_to(m)

    for i,(inter,data) in enumerate(zip(INTERSECTIONS,inter_data)):
        color = congestion_color(data["level"])
        is_em = (i==emergency_idx)
        cam_label = ("EMERGENCY " if is_em else "")+"CAM "+str(i+1)
        popup_html = (
            "<b>"+cam_label+": "+inter["name"]+"</b><br>"
            "Congestion: <b>"+data["level"].upper()+"</b> ("+str(round(data["score"],2))+")<br><br>"
            "Cars:"+str(data["counts"].get("car",0))+" "
            "Bus:"+str(data["counts"].get("bus",0))+" "
            "Bike:"+str(data["counts"].get("bicycle",0))+"<br>"
            +("<b style='color:red'>EMERGENCY HERE</b>" if is_em else "")
        )
        folium.CircleMarker(
            location=inter["coords"], radius=16,
            color="black", weight=2, fill=True,
            fill_color=color, fill_opacity=0.9,
            popup=folium.Popup(popup_html, max_width=220),
            tooltip=cam_label+" -- "+data["level"].upper()+" ("+str(round(data["score"],2))+")"
        ).add_to(m)
        folium.Marker(
            location=inter["coords"],
            icon=folium.DivIcon(
                html='<div style="font-size:10px;font-weight:bold;color:white;background:'+color+';padding:2px 6px;border-radius:4px;border:1px solid black;white-space:nowrap">'+cam_label+'</div>',
                icon_size=(100,20), icon_anchor=(50,10))
        ).add_to(m)

    if route_geometry:
        rc = [[pt[1],pt[0]] for pt in route_geometry["coordinates"]]
        folium.PolyLine(rc, color="#0044FF", weight=7, opacity=0.9, dash_array="10 5", tooltip="Emergency Route").add_to(m)
        if duration_s and distance_m:
            eta  = round(duration_s/60,1)
            dist = round(distance_m/1000,2)
            hn   = nearest_hospital["name"] if nearest_hospital else ""
            banner = '<div style="position:fixed;top:15px;right:15px;z-index:9999;background:#0044FF;color:white;padding:12px 18px;border-radius:10px;font-size:13px;font-weight:bold;">EMERGENCY ROUTE<br>Hospital: '+hn+'<br>Distance: '+str(dist)+' km  ETA: '+str(eta)+' min</div>'
            m.get_root().html.add_child(folium.Element(banner))
    else:
        pts = []
        if emergency_idx is not None:
            pts.append(INTERSECTIONS[emergency_idx]["coords"])
        for i,data in enumerate(inter_data):
            if i!=emergency_idx and data["level"] not in ["high","critical"]:
                pts.append(INTERSECTIONS[i]["coords"])
        if nearest_hospital:
            pts.append(nearest_hospital["coords"])
        if len(pts)>=2:
            folium.PolyLine(pts, color="#0044FF", weight=5, opacity=0.8, dash_array="8").add_to(m)

    legend = '<div style="position:fixed;bottom:25px;left:25px;z-index:9999;background:white;padding:14px 18px;border-radius:10px;border:2px solid #555;font-size:12px;"><b>Congestion</b><br><br><span style="color:green">Low</span><br><span style="color:orange">Medium</span><br><span style="color:red">High</span><br><span style="color:darkred">Critical</span><br><br><span style="color:#0044FF">--- Emergency Route</span></div>'
    m.get_root().html.add_child(folium.Element(legend))

    path = "/tmp/map.html"
    m.save(path)
    with open(path) as f:
        raw = f.read()
    return '<iframe srcdoc="' + raw.replace('"', "&quot;") + '" width="100%" height="540px" frameborder="0"></iframe>'

def run_pipeline(img1,img2,img3,img4,img5,img6,conf):
    images = [i for i in [img1,img2,img3,img4,img5,img6] if i is not None]
    if not images:
        return None,"<p style='color:red'>Upload at least 1 image</p>","No images uploaded"
    while len(images)<6:
        images.append(images[-1])

    inter_data,annotated_imgs,summary_lines = [],[],[]
    emergency_idx = None

    for i,img in enumerate(images[:6]):
        counts,score,level,emergency,boxes = analyze_image(img,conf)
        annotated_imgs.append(draw_boxes(img,boxes))
        inter_data.append({"counts":counts,"score":score,"level":level,"emergency":emergency})
        if emergency and emergency_idx is None:
            emergency_idx = i
        em = " EMERGENCY" if emergency else ""
        summary_lines.append(
            "CAM "+str(i+1)+" -- "+INTERSECTIONS[i]["name"]+"\n"
            "  Congestion: "+level.upper()+" ("+str(round(score,2))+")"+em+"\n"
            "  Cars:"+str(counts.get("car",0))
            +"  Bus:"+str(counts.get("bus",0))
            +"  Bike:"+str(counts.get("bicycle",0))
            +"  Moto:"+str(counts.get("motorbike",0))
            +"  Person:"+str(counts.get("person",0))
        )

    nearest_hospital = None
    route_geometry   = None
    duration_s       = None
    distance_m       = None

    if emergency_idx is not None:
        origin = INTERSECTIONS[emergency_idx]["coords"]
        nearest_hospital = find_nearest_hospital(origin)
        route_pts = [origin]
        for i,data in enumerate(inter_data):
            if i!=emergency_idx and data["level"] not in ["high","critical"]:
                route_pts.append(INTERSECTIONS[i]["coords"])
        route_pts.append(nearest_hospital["coords"])
        route_geometry,duration_s,distance_m = get_osrm_route(route_pts)

    map_html = build_map(inter_data,emergency_idx,route_geometry,nearest_hospital,duration_s,distance_m)

    overall = sum(d["score"] for d in inter_data)/len(inter_data)
    olevel  = "low" if overall<0.25 else "medium" if overall<0.50 else "high" if overall<0.75 else "critical"

    if emergency_idx is not None:
        eta_str  = "~"+str(round(duration_s/60,1))+" min" if duration_s else "N/A"
        dist_str = str(round(distance_m/1000,2))+" km" if distance_m else str(nearest_hospital.get("distance_km","?"))+" km"
        status = (
            "EMERGENCY VEHICLE DETECTED!\n"+"="*40+"\n"
            "Location: CAM "+str(emergency_idx+1)+" -- "+INTERSECTIONS[emergency_idx]["name"]+"\n"
            "Hospital: "+nearest_hospital["name"]+"\n"
            "Distance: "+dist_str+"\n"
            "ETA     : "+eta_str+"\n\n"
        )
        origin = INTERSECTIONS[emergency_idx]["coords"]
        status += "ALL HOSPITALS (by distance):\n"
        for h in sorted(HOSPITALS, key=lambda h: haversine(origin,h["coords"])):
            dist = round(haversine(origin,h["coords"]),2)
            mark = " <- SELECTED" if h["name"]==nearest_hospital["name"] else ""
            status += "  "+h["name"]+" ("+str(dist)+" km)"+mark+"\n"
        status += "\n"
    else:
        status = "No emergency vehicle detected\n\n"

    status += "ROAD: "+olevel.upper()+" ("+str(round(overall,2))+")\n"+"="*40+"\n\n"
    status += "\n\n".join(summary_lines)
    return make_grid(annotated_imgs), map_html, status

with gr.Blocks(title="Traffic AI Boring Road Patna", theme=gr.themes.Soft()) as app:
    gr.Markdown("""
    # Traffic Detection and Emergency Vehicle Priority System
    **Boring Road, Patna** | YOLOv8 + OSRM Nearest Hospital Routing
    - Street vehicles detected by YOLOv8-COCO
    - Emergency vehicles detected by Custom YOLOv8-v2
    - Auto-routes to nearest hospital
    """)
    with gr.Row():
        with gr.Column(scale=4):
            gr.Markdown("### CCTV Camera Feeds")
            with gr.Row():
                img1=gr.Image(label="CAM 1 PWC Crossing",type="numpy",height=170)
                img2=gr.Image(label="CAM 2 Boring Rd Square",type="numpy",height=170)
                img3=gr.Image(label="CAM 3 SK Puri",type="numpy",height=170)
            with gr.Row():
                img4=gr.Image(label="CAM 4 Nageshwar Colony",type="numpy",height=170)
                img5=gr.Image(label="CAM 5 Rajendra Nagar",type="numpy",height=170)
                img6=gr.Image(label="CAM 6 AN College",type="numpy",height=170)
        with gr.Column(scale=1):
            gr.Markdown("### Controls")
            conf_slider=gr.Slider(0.05,0.50,value=0.25,step=0.05,label="Confidence Threshold")
            run_btn=gr.Button("Analyze and Route",variant="primary",size="lg")
            gr.Markdown("Congestion: Low | Medium | High | Critical\nRouting: OSRM nearest hospital")
    with gr.Row():
        with gr.Column(scale=2):
            output_grid=gr.Image(label="Detection Results",height=420)
        with gr.Column(scale=1):
            output_text=gr.Textbox(label="Analysis",lines=24)
    gr.Markdown("### Live Map and Emergency Route")
    output_map=gr.HTML()
    run_btn.click(
        fn=run_pipeline,
        inputs=[img1,img2,img3,img4,img5,img6,conf_slider],
        outputs=[output_grid,output_map,output_text])

app.launch()
