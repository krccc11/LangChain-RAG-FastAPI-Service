import os
import requests


def _get_config():
    """从环境变量读取和风天气配置"""
    api_host = os.getenv("QWEATHER_API_HOST")
    api_key = os.getenv("QWEATHER_API_KEY")
    if not api_host or not api_key:
        raise RuntimeError(
            "请设置环境变量 QWEATHER_API_HOST 和 QWEATHER_API_KEY，"
            "可在 backend/.env 文件中配置"
        )
    return api_host, api_key


def get_location_id(city_name, api_host, api_key):
    """
    使用 API KEY 认证获取城市 LocationID
    """
    url = f"https://{api_host}/geo/v2/city/lookup"
    params = {"location": city_name}
    headers = {
        "X-QW-Api-Key": api_key,
        "Accept-Encoding": "gzip",
    }

    try:
        response = requests.get(url, params=params, headers=headers, timeout=10)
        print(f"[Geo] HTTP状态码: {response.status_code}")

        if response.status_code == 200:
            data = response.json()
            if data.get("code") == "200" and data.get("location"):
                return data["location"][0]["id"]
            else:
                print("[Geo] API 业务报错:", data)
                return None
        else:
            print("[Geo] 请求失败:", response.text)
            return None

    except Exception as e:
        print(f"[Geo] 请求异常: {e}")
        return None


def get_weather(city_name, api_host=None, api_key=None):
    """
    获取城市实时天气，返回格式化的中文描述。
    api_host 和 api_key 可选，不传则从环境变量自动读取。
    """
    if api_host is None or api_key is None:
        api_host, api_key = _get_config()
    # 1. 先查 LocationID
    location_id = get_location_id(city_name, api_host, api_key)
    if not location_id:
        return f"未找到城市「{city_name}」的天气信息"

    # 2. 用 LocationID 请求实时天气
    url = f"https://{api_host}/v7/weather/now"
    params = {"location": location_id}
    headers = {
        "X-QW-Api-Key": api_key,
        "Accept-Encoding": "gzip",
    }

    try:
        response = requests.get(url, params=params, headers=headers, timeout=10)
        print(f"[Weather] HTTP状态码: {response.status_code}")

        if response.status_code != 200:
            return f"获取天气失败（状态码 {response.status_code}）"

        data = response.json()
        now = data.get("now", {})
        if not now:
            return f"「{city_name}」暂无天气数据"

        return (
            f"「{city_name}」当前天气：{now.get('text', '未知')}，"
            f"气温 {now.get('temp', 'N/A')}℃，"
            f"体感温度 {now.get('feelsLike', 'N/A')}℃，"
            f"{now.get('windDir', '')}风 {now.get('windScale', '')}级，"
            f"相对湿度 {now.get('humidity', 'N/A')}%"
        )

    except Exception as e:
        return f"获取天气失败：{e}"


# ================= 测试调用 =================
if __name__ == "__main__":
    api_host, api_key = _get_config()
    weather = get_weather("北京", api_host, api_key)
    print("天气结果:", weather)
