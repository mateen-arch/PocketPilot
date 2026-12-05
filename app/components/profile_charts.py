"""Offline accessible profile percentile bars and a four-axis comparison radar."""
import html
import math

def percentile_svg(report):
    labels={'app_usage_min':'App use','screen_on_hours':'Screen time','battery_mah':'Battery use','data_mb':'Mobile data'}
    rows=[]
    for key,label in labels.items():
        value=max(0,min(100,float(report[key].iloc[0])))
        rows.append(f'<text x="8" y="{22+len(rows)*25}">{label}</text><rect x="120" y="{10+len(rows)*25}" width="220" height="12" rx="6" fill="#d9ded8"/><rect x="120" y="{10+len(rows)*25}" width="{value*2.2:.1f}" height="12" rx="6" fill="#147d78"/><text x="350" y="{22+len(rows)*25}">{value:.0f}th</text>')
    return '<svg viewBox="0 0 400 120" role="img" aria-label="Percentile rank against the training reference distribution" xmlns="http://www.w3.org/2000/svg" font-size="12" fill="var(--ink, #182629)">'+''.join(rows)+'</svg>'

def radar_svg(observed,centroids,assigned_label):
    metrics=['app_usage_min','screen_on_hours','battery_mah','data_mb']; labels=['App min','Screen h','Battery mAh','Data MB']; names=list(centroids.index)
    maximum={m:max([float(observed[m]),*centroids[m].astype(float).tolist(),1.0]) for m in metrics}
    def points(values):
        xy=[]
        for i,m in enumerate(metrics):
            angle=math.radians(-90+i*90); radius=78*max(0,min(1,float(values[m])/maximum[m]));xy.append((150+radius*math.cos(angle),112+radius*math.sin(angle)))
        return ' '.join(f'{x:.1f},{y:.1f}' for x,y in xy)
    obs=points(observed); assigned=centroids.loc[assigned_label].to_dict(); comp=points(assigned)
    axes=''.join(f'<text x="{150+105*math.cos(math.radians(-90+i*90)):.1f}" y="{112+105*math.sin(math.radians(-90+i*90)):.1f}" text-anchor="middle">{html.escape(labels[i])}</text>' for i in range(4))
<<<<<<< HEAD
    return f'<svg viewBox="0 0 300 285" role="img" aria-label="Usage comparison radar: observed values and {html.escape(str(assigned_label))} centroid" xmlns="http://www.w3.org/2000/svg" font-size="11"><polygon points="{points({m:maximum[m] for m in metrics})}" fill="none" stroke="#9aa8a1" stroke-dasharray="3 3"/><polygon points="{comp}" fill="#d9a441" fill-opacity=".18" stroke="#99620a" stroke-width="2"/><polygon points="{obs}" fill="#147d78" fill-opacity=".2" stroke="#147d78" stroke-width="2"/>{axes}<circle cx="15" cy="246" r="4" fill="#147d78"/><text x="25" y="250">You</text><circle cx="15" cy="270" r="4" fill="#d9a441"/><text x="25" y="274">Assigned centroid: {html.escape(str(assigned_label))}</text></svg>'
=======
    return f'<svg viewBox="0 0 300 230" role="img" aria-label="Usage comparison radar: observed values and {html.escape(str(assigned_label))} centroid" xmlns="http://www.w3.org/2000/svg" font-size="11" fill="var(--ink, #182629)"><polygon points="{points({m:maximum[m] for m in metrics})}" fill="none" stroke="#9aa8a1" stroke-dasharray="3 3"/><polygon points="{comp}" fill="#d9a441" fill-opacity=".18" stroke="#99620a" stroke-width="2"/><polygon points="{obs}" fill="#147d78" fill-opacity=".2" stroke="#147d78" stroke-width="2"/>{axes}<text x="10" y="215">● You　 ● Assigned centroid: {html.escape(str(assigned_label))}</text></svg>'
>>>>>>> 5901df5db41518adaa0a92563c6b80f0540725df
