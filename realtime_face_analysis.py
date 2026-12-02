import cv2
import numpy as np
import threading
import queue
import time
import base64
import os
import shutil
from aip import AipFace
from icrawler.builtin import BingImageCrawler
from pyecharts import options as opts
from pyecharts.charts import Bar

# ========== 百度密钥 ==========
APP_ID = "YOUR_APP_ID"
API_KEY = "YOUR_API_KEY"
SECRET_KEY = "YOUR_SECRET_KEY"


class FaceDetectionManager:
    """这是人脸检测管理器，利用多线程异步去调用百度人脸API，不阻塞画面"""
    def __init__(self, app_id, api_key, secret_key):
        self.client = AipFace(app_id, api_key, secret_key)
        self.image_queue, self.result_queue = self._start_baidu_thread()
        self.last_send_time = 0
        self.current_result = None

    def _start_baidu_thread(self):
        image_queue = queue.Queue(maxsize=1)
        result_queue = queue.Queue(maxsize=1)
        last_image = None

        def baidu_worker():
            nonlocal last_image
            while True:
                try:
                    image = image_queue.get(timeout=0.1)
                    if image is None:
                        image_queue.task_done()
                        continue
                    image_changed = True
                    if last_image is not None:
                        diff = cv2.absdiff(image, last_image)
                        mean_diff = np.mean(diff)
                        if mean_diff < 10:
                            image_changed = False
                    if image_changed:
                        last_image = image.copy()
                        _, data = cv2.imencode('.jpg', image)
                        content = base64.b64encode(data).decode('utf-8')
                        options = {'face_field': 'beauty,age'}
                        json_data = self.client.detect(content, 'BASE64', options)
                        res = None
                        code = json_data.get("error_code")
                        if code == 0:
                            face_list = json_data['result']['face_list']
                            if face_list:
                                face = face_list[0]
                                beauty = face["beauty"]
                                age = face["age"]
                                loc = face["location"]
                                left = loc["left"]
                                top = loc["top"]
                                fw = loc["width"]
                                fh = loc["height"]
                                res = (beauty, age, (left, top, fw, fh))
                        elif code == 222202:
                            print("[百度] 未检测到人脸")
                        elif code == 14:
                            print("[百度] 密钥错误，请核对APP_ID/KEY")
                        else:
                            print(f"[百度] error:{code}, msg:{json_data.get('error_msg')}")
                        if not result_queue.empty():
                            result_queue.get()
                        result_queue.put(res)
                    image_queue.task_done()
                except queue.Empty:
                    continue
                except Exception as e:
                    print("线程内部异常：", e)
                    if not image_queue.empty():
                        try:
                            image_queue.get(False)
                            image_queue.task_done()
                        except:
                            pass
        t = threading.Thread(target=baidu_worker, daemon=True)
        t.start()
        return image_queue, result_queue

    def process_frame(self, image, send_interval=0.5):
        if image is None:
            return image
        now = time.time()
        if now - self.last_send_time >= send_interval:
            self.last_send_time = now
            if not self.image_queue.empty():
                try:
                    self.image_queue.get(False)
                    self.image_queue.task_done()
                except:
                    pass
            try:
                self.image_queue.put(image.copy(), block=False)
            except queue.Full:
                pass
        if not self.result_queue.empty():
            try:
                self.current_result = self.result_queue.get(block=False)
                self.result_queue.task_done()
            except:
                pass
        if self.current_result is not None:
            beauty_score, age, (left, top, fw, fh) = self.current_result
            x1, y1 = int(left), int(top)
            x2, y2 = int(left + fw), int(top + fh)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            text1 = f"Beauty: {round(beauty_score)}"
            text2 = f"Age: {round(age)}"
            cv2.putText(image, text1, (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)
            cv2.putText(image, text2, (x1, max(y1 - 40, 45)),
                        cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)
        return image


def camera_mode():
    """模式1：摄像头实时检测"""
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cv2.namedWindow('output', cv2.WINDOW_NORMAL)
    print(f"cap.isOpened() = {cap.isOpened()}")
    if not cap.isOpened():
        print(' 无法打开摄像头！尝试更换编号1或者去掉CAP_DSHOW')
        cap.release()
        return
    print(' 摄像头打开成功，按 q 退出')
    face_mgr = FaceDetectionManager(APP_ID, API_KEY, SECRET_KEY)
    while True:
        ret, img = cap.read()
        if not ret:
            print(" 读取画面失败，摄像头断流")
            break
        img = cv2.flip(img, 1)
        draw_img = face_mgr.process_frame(img, send_interval=0.5)
        cv2.imshow('output', draw_img)
        key = cv2.waitKey(5) & 0xff
        if key == ord('q'):
            print("退出摄像头模式")
            break
    cap.release()
    cv2.destroyAllWindows()


def get_img_content(img_path):
    with open(img_path, 'rb') as f:
        data = f.read()
    content = base64.b64encode(data)
    base_str = content.decode('utf-8')
    return base_str


def detect_face(client, base_str):
    options = {'face_field': 'beauty,age'}
    res_json = client.detect(base_str, 'BASE64', options)
    return res_json


def crawl_bing(keyword, max_num):
    if os.path.exists('bing'):
        shutil.rmtree('bing')
    crawler = BingImageCrawler(
        feeder_threads=1,
        parser_threads=2,
        downloader_threads=4,
        storage={'root_dir': "bing"}
    )
    crawler.crawl(keyword=keyword, max_num=max_num)


def parser_json(res_json):
    code = res_json.get('error_code', -1)
    if code == 0:
        face_list = res_json['result']['face_list']
        if len(face_list) > 0:
            beauty = face_list[0]['beauty']
            return beauty
    # 检测不到人脸返回None，不加入图表
    return None


def spider_mode():
    """模式2：爬虫模式，下载图片、检测颜值、生成柱状图html"""
    keyword = input('请输入要爬取的图片关键字：')
    max_num = int(input('请输入最多爬取的图片数量:'))
    print(f"开始从Bing下载【{keyword}】图片，数量：{max_num}")
    crawl_bing(keyword, max_num)
    client = AipFace(APP_ID, API_KEY, SECRET_KEY)
    beauties = []
    labels = []
    file_list = os.listdir('bing')
    for fname in file_list:
        img_path = os.path.join("bing", fname)
        base64_img = get_img_content(img_path)
        ret_json = detect_face(client, base64_img)
        beauty_score = parser_json(ret_json)
        if beauty_score is not None:
            print(f"{fname}  颜值: {beauty_score:.1f}")
            beauties.append(beauty_score)
            labels.append(fname)
        else:
            print(f"{fname}  未检测到人脸，跳过")
        time.sleep(1)
    # 生成柱状图，横轴文件名，纵轴颜值
    bar = Bar()
    bar.add_xaxis(labels)
    bar.add_yaxis("颜值分数", beauties)
    bar.set_global_opts(
        title_opts=opts.TitleOpts(title=f"{keyword}图片颜值分布"),
        xaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(rotate=-15))
    )
    html_name = f"{keyword}_颜值分布.html"
    bar.render(html_name)
    print(f"\n 全部处理完成！：{html_name}，")


if __name__ == '__main__':
    print("1. 摄像头模式")
    print("2. 爬虫模式")
    choice = input("请输入选择(1/2): ")
    if choice == "1":
        camera_mode()
    elif choice == "2":
        spider_mode()
    else:
        print("输入错误，程序退出")
