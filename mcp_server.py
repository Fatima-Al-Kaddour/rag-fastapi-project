import math
from fastmcp import FastMCP

mcp = FastMCP("Telecom AI MCP Server")


@mcp.tool
def calculate_snr_db(signal_power: float, noise_power: float) -> dict:
    """Calculate Signal-to-Noise Ratio (SNR) in decibels (dB) from signal power and noise power."""
    if signal_power <= 0 or noise_power <= 0:
        return {"error": "Signal power and noise power must be positive numbers."}

    snr_db = 10 * math.log10(signal_power / noise_power)
    return {
        "signal_power": signal_power,
        "noise_power": noise_power,
        "snr_db": round(snr_db, 2),
    }


@mcp.resource("info://project-overview")
def get_project_overview() -> dict:
    """Provide basic information about the current AI engineering lab server."""
    return {
        "server": "Telecom AI MCP Server",
        "capabilities": ["calculate_snr_db tool", "project-overview resource"],
        "domain": "Telecommunications & AI Engineering",
    }


if __name__ == "__main__":
    mcp.run()