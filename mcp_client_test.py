import asyncio
from fastmcp import Client
from mcp_server import mcp


async def main():
    async with Client(mcp) as client:
        tools = await client.list_tools()
        resources = await client.list_resources()

        print("الأدوات المتاحة في الخادم:", [t.name for t in tools])
        print("الموارد المتاحة في الخادم:", [str(r.uri) for r in resources])

        result = await client.call_tool(
            "calculate_snr_db",
            {"signal_power": 200, "noise_power": 50},
        )
        print("نتيجة استدعاء calculate_snr_db عبر MCP:", result)


if __name__ == "__main__":
    asyncio.run(main())